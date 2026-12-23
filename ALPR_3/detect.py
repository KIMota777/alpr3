"""Два последовательных детектора YOLO. Рамки заданы как [x1, y1, x2, y2)."""
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
SIDE = 640
TRANSPORT = {2: 'car', 5: 'bus', 7: 'truck'}


def prepare(frame, size=SIDE):
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    dx, dy = (SIDE - nw) // 2, (SIDE - nh) // 2
    square = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    square[dy:dy+nh, dx:dx+nw] = cv2.resize(frame, (nw, nh))
    blob = cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True)

    def restore(box):
        x1, y1, x2, y2 = box
        return [max(0, round((x1 - dx) * w / nw)),
                max(0, round((y1 - dy) * h / nh)),
                min(w, round((x2 - dx) * w / nw)),
                min(h, round((y2 - dy) * h / nh))]
    return blob, restore


def crop(frame, box):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def model(name):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    return ort.InferenceSession(str(MODELS / name), sess_options=opt,
                                providers=['CPUExecutionProvider'])


class Detector:
    def __init__(self):
        self.cars = model('car.onnx')
        self.plates = model('plate.onnx')

    def vehicles(self, frame):
        cars = self._vehicles(frame, SIDE)
        # У крупных машин у края кадра может не хватить контекста.
        # Уменьшаем снимок внутри того же входа 640 × 640.
        if not cars:
            return self._vehicles(frame, SIDE // 2)
        pixels = frame.shape[0] * frame.shape[1]
        if area(cars[0]['box']) < 0.25 * pixels:
            # Принимаем только явно более крупную рамку, сохраняя
            # исходные машины. Пересечение по IoU не превысит 0,5.
            large = self._vehicles(frame, SIDE // 2)
            if large and area(large[0]['box']) >= 0.50 * pixels:
                cars.insert(0, large[0])
        return cars[:20]

    def _vehicles(self, frame, size):
        blob, restore = prepare(frame, size)
        pred = self.cars.run(None, {'images': blob})[0][0].T
        labels = pred[:, 4:].argmax(axis=1)
        scores = pred[np.arange(len(pred)), 4 + labels]
        keep = (scores >= 0.30) & np.isin(labels, list(TRANSPORT))
        boxes = pred[keep, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        scores, labels = scores[keep], labels[keep]
        accepted = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.30, 0.45)
        result = []
        for i in np.ravel(accepted):
            x, y, w, h = boxes[i]
            box = restore((x, y, x + w, y + h))
            if area(box) > 0:
                result.append(dict(box=box, score=round(float(scores[i]), 4),
                                   category=TRANSPORT[labels[i]]))
        return sorted(result, key=lambda car: area(car['box']), reverse=True)[:20]

    def plate(self, frame, vehicle):
        view = crop(frame, vehicle)
        plate = self._plate(view, vehicle, SIDE)
        if plate is None and view.shape[1] >= 128:
            # Повторный поиск с полями, без изменения координат автомобиля.
            plate = self._plate(view, vehicle, 3 * SIDE // 4)
        return plate

    def _plate(self, view, vehicle, size):
        # У второй модели подавление дубликатов уже входит в граф ONNX.
        blob, restore = prepare(view, size)
        rows = self.plates.run(None, {'images': blob})[0]
        best = None
        threshold = 0.25
        for row in sorted(rows, key=lambda r: -r[6]):
            if row[6] < threshold:
                break
            box = restore(row[1:5])
            if area(box) <= 0:
                continue
            # На фоне бывают чужие знаки. Если оценки близки, предпочитаем
            # крупный знак в пределах той же машины.
            if best is None:
                threshold = max(threshold, float(row[6]) - 0.05)
            if best is None or area(box) > area(best['box']):
                absolute = [v + vehicle[i % 2] for i, v in enumerate(box)]
                best = dict(box=absolute, score=round(float(row[6]), 4))
        return best
