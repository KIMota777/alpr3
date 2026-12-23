"""Проверка с подготовленным кэшем без нового обучения и вычисления признаков."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import cv2
import onnx
import onnxruntime as ort
import local_cache
import train_local
from get_train import INDEX_HASH

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / 'models'


def verify_dataset(cache):
    index = HERE / 'index.csv'
    assert hashlib.sha256(index.read_bytes()).hexdigest() == INDEX_HASH
    with index.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    permutation = np.random.default_rng(42).permutation(len(rows))
    expected = np.array([rows[i]['target'] for i in permutation])
    with np.load(cache / 'train.npz', allow_pickle=False) as z:
        x, y = z['x'], z['labels']
    assert x.shape == (12000, 48, 208) and x.dtype == np.uint8
    np.testing.assert_array_equal(y, expected)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(413)
    for job, n in enumerate((12000, 11000, 11000)):
        features = np.load(cache / f'local{job}.npy', mmap_mode='r')
        assert features.shape == (n, 48, 384) and features.dtype == np.float16
        reconstructed = []
        # Применяем операции подготовки в том же порядке, без запуска ONNX.
        for im, label in zip(x[:n], y[:n]):
            if job == 2 and rng.random() < .6:
                im, label = local_cache.swap(im, label, rng)
            if job > 0:
                im = local_cache.distort(im, rng)
            if job == 2 and rng.random() < .6:
                im = cv2.GaussianBlur(im, (5, 5), rng.uniform(.5, 1.5))
            reconstructed.append(label)
        actual = np.load(cache / f'local_labels{job}.npy')
        np.testing.assert_array_equal(actual, reconstructed)
    print('Порядок исходных и изменённых меток совпадает с кэшем.', flush=True)


def verify_model(cache):
    torch.set_num_threads(6)
    # Оба графа повторно формируются только в памяти.
    with patch.object(onnx, 'save') as save:
        local_cache.local_cut()
        graph = save.call_args.args[0].SerializeToString()
    assert graph == (MODELS / 'local.onnx').read_bytes(), 'Отличается граф признаков'
    features = np.load(cache / 'local0.npy', mmap_mode='r')[11000:].astype(np.float32)
    truth = train_local.encode(np.load(cache / 'local_labels0.npy')[11000:])
    net = train_local.LocalHead()
    net.load_state_dict(torch.load(cache / 'bestlocal.pt', map_location='cpu', weights_only=True))
    net.eval()
    with torch.inference_mode():
        pred = net(torch.from_numpy(features))
        tp = train_local.score(pred, truth)[0]
    stream = io.BytesIO()
    export = torch.onnx.export
    def to_memory(model, example, path, **kwargs):
        return export(model, example, stream, **kwargs)
    with patch.object(torch.onnx, 'export', to_memory):
        train_local.export_local(net)
    raw = stream.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(raw))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    for name, blob in [('Экспорт', raw), ('Поставка', (MODELS / 'local_head.onnx').read_bytes())]:
        sess = ort.InferenceSession(blob, options, providers=['CPUExecutionProvider'])
        got = sess.run(['logits'], {'features':features})[0].argmax(2)
        hits = int((got == truth.numpy()).all(axis=1).sum())
        print(f'{name} ONNX {hits}/1000. PyTorch {tp}/1000.', flush=True)
        if name == 'Экспорт':
            np.testing.assert_array_equal(got, pred.argmax(2).numpy())
        else:
            print('Совпадение всех предсказаний с поставкой', np.array_equal(got, pred.argmax(2).numpy()))
        if name == 'Поставка' and hits != 962:
            raise RuntimeError('Не воспроизведена контрольная метрика поставки')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE)
    args = parser.parse_args()
    verify_dataset(args.cache)
    verify_model(args.cache)
