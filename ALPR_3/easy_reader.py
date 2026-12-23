"""EasyOCR english_g2 в ONNX. Детекцию текста заменяет рамка второго YOLO."""
from collections import Counter
import cv2
import numpy as np
from detect import model
from geometry import rectify, separator
from recognition import LAT, normalize

# Индекс 0 — пустой такт CTC. В english_g2 цифры имеют индексы 1–10,
# прописные латинские буквы — 45–70, строчные — 71–96.
DIGITS = '0123456789'
ALPHABET = '\0' + DIGITS + 34 * ' ' + 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
MAIN = np.array([0] + [ALPHABET.index(c) for c in DIGITS + LAT])
REGION = np.arange(11)


def decode_ctc(logits, allowed):
    ids = allowed[logits[:, allowed].argmax(axis=1)]
    # Сначала объединяем повторы, затем убираем пустые такты.
    active = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
    return ''.join(ALPHABET[i] for i in ids[active])


def prepare(parts, width):
    batch = []
    for part in parts:
        image = cv2.resize(part, (width, 64), interpolation=cv2.INTER_CUBIC)
        batch.append(image)
    return np.array(batch, np.float32)[:, None] / 127.5 - 1.0


def fields(gray):
    plate = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    cut = separator(plate)
    binary = cv2.threshold(plate, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4)).apply(plate)
    stems, codes = [], []
    for view in (plate, binary, contrast):
        for d in (0, 6):
            main = view[7+d:104-d, 14+2*d:cut-4-d]
            region = view[7+d//2:74-d//2, cut+8+d//2:496-d//2]
            a, b = 3*d, 20
            stems.append(cv2.copyMakeBorder(main,a,a,a,a,0,value=255))
            codes.append(cv2.copyMakeBorder(region,b,b,b,b,0,value=255))
    return stems, codes


def vote(values):
    counts = Counter(v for v in values if v)
    if not counts:
        return '', 0
    key, n = counts.most_common(1)[0]
    return (key, n) if list(counts.values()).count(n) == 1 else ('', 0)


class EasyReader:
    def __init__(self):
        self.ocr = model('english_g2.onnx')
        self.input = self.ocr.get_inputs()[0].name

    def read(self, images, width, alphabet):
        X = prepare(images, width)
        logits = self.ocr.run(None, {self.input: X})[0]
        return [decode_ctc(row, alphabet) for row in logits]

    def recognize(self, frame, box):
        x1, y1, x2, y2 = box
        result = dict(text='', raw_main='', raw_region='', rectified=False,
                      decision='small', matches=0, score_ocr=None)
        if x2-x1 < 32 or y2-y1 < 9 or x2-x1 < y2-y1:
            return result
        gray, ok = rectify(frame, box)
        stems, codes = fields(gray)
        main = self.read(stems, 224, MAIN)
        regions = self.read(codes, 104, REGION)
        # Дополнительная ширина для тесно расположенных цифр региона.
        regions += self.read(codes[1::2], 144, REGION)
        # По краям вертикальные рамки выглядят как лишняя единица.
        clean = [s.strip('1') if len(s) == 7 else s for s in main]
        stem, n = vote([normalize(s + '00')[:6] for s in clean if len(s)==6])
        code, m = vote([r for r in regions if len(r) in (2, 3)])
        text = normalize(stem + code) if min(n, m) >= 2 else ''
        result.update(text=text, raw_main=stem, raw_region=code, matches=min(n, m),
                      rectified=ok, main_readings=main, region_readings=regions,
                      decision='consensus' if text else 'reject')
        return result
