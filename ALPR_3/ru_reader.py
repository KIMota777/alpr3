"""Чтение обычных российских регистрационных знаков по признакам EasyOCR."""
import cv2
import numpy as np
from detect import model, crop
from geometry import rectify
from align import aligned
from recognition import normalize

ABC = '0123456789ABEKMHOPCTYX_'


def norm(img):
    a = cv2.resize(img, (192, 48), interpolation=cv2.INTER_AREA)
    h = cv2.calcHist([a], [0], None, [256], [0, 256]).ravel().cumsum()
    low, high = np.searchsorted(h, [a.size * .025, a.size * .975])
    v = (a.astype(np.float32) - float(low)) * (2. / max(24, int(high - low)))
    return np.clip(v - 1., -1., 1.)


def border(image, x, y):
    """Поля компенсируют слишком тесную рамку вокруг знака."""
    h, w = image.shape
    x, y = round(w * x), round(h * y)
    return cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_CONSTANT, value=35)


def variants(frame, box):
    raw = cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2GRAY)
    gray, ok = rectify(frame, box)
    result = []
    for im in (gray, raw):
        result.extend([im, border(im, .02, .04), border(im, .05, .09),
                       border(im, .02, .105)])
    extra = aligned(frame, box)
    result.extend(extra)
    # Дополнительно усиливаем границы на двух вырезках из каждой группы.
    for i in range(0, len(result), 4):
        for im in result[i:i+2]:
            small = cv2.resize(im, (192, 48))
            blur = cv2.GaussianBlur(small, (0, 0), 1.5)
            result.append(cv2.addWeighted(small, 2., blur, -1., 0))
    return result, ok or bool(extra)


def softmax(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def decode_slots(logits):
    return ''.join(ABC[i] for i in logits.argmax(-1)).rstrip('_')


class PlateReader:
    def __init__(self):
        self.features = model('local.onnx')
        self.head = model('local_head.onnx')

    def infer(self, images):
        x = np.stack([norm(img) for img in images])[:, None]
        maps = self.features.run(None, {'input': x})[0]
        seq = maps.transpose(0, 3, 2, 1).reshape(len(x), 48, 384)
        return self.head.run(None, {'features': seq})[0]

    def recognize(self, frame, box):
        x1, y1, x2, y2 = box
        result = dict(text='', raw_main='', raw_region='', rectified=False,
                      decision='small', matches=0, score_ocr=None)
        if x2 - x1 < 32 or y2 - y1 < 9 or x2 - x1 < y2 - y1:
            return result
        # На сплошной полосе, закрывающей знаки, сеть может угадать цифры.
        center = cv2.resize(crop(frame, box), (192, 48))[21:26, 34:150]
        if cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).std() < 5:
            result['decision'] = 'covered'
            return result
        images, ok = variants(frame, box)
        logits = self.infer(images)
        scores = softmax(logits).max(-1).prod(-1)
        # Усиливаем вклад уверенных вырезок. Оценка не является
        # калиброванной вероятностью правильного ответа.
        weights = (scores / max(float(scores.max()), 1e-30)) ** 8
        total = np.average(logits, axis=0, weights=weights)
        candidate = decode_slots(total)
        score = float(softmax(total).max(-1).prod())
        variants_read = [decode_slots(row) for row in logits]
        n = variants_read.count(candidate)
        text = normalize(candidate) if score >= .45 and n >= 2 else ''
        result.update(text=text, raw_main=candidate[:6], raw_region=candidate[6:],
                      rectified=ok, matches=n, score_ocr=round(score, 5),
                      main_readings=[s[:6] for s in variants_read],
                      region_readings=[s[6:] for s in variants_read],
                      decision='consensus' if text else 'reject')
        return result
