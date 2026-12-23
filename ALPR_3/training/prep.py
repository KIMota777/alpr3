"""Преобразуем только обучающие вырезки в компактный массив. Не читаем тестовые фото."""
import cv2, numpy as np, csv, time, sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
def readimage(r):
    path=folder/r['file']
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=r['sha256']:
        raise ValueError(path.name)
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(208,48),interpolation=cv2.INTER_AREA if im.shape[1]>208 else cv2.INTER_CUBIC)
if __name__=='__main__':
    folder=Path(sys.argv[1])/'images'
    index=folder.parent/'index.csv'
    cv2.setNumThreads(1)
    records=list(csv.DictReader(index.open(encoding='utf-8-sig')))
    assert len(records)==12000
    with ThreadPoolExecutor(max_workers=5) as pool:
        x=np.stack(list(pool.map(readimage,records)))
    names=np.array([r['target'] for r in records])
    idx=np.random.default_rng(42).permutation(len(names))
    np.savez(P/'train.npz',x=x[idx],labels=names[idx])
    print(x.shape,names.shape)
