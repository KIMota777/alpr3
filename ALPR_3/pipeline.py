"""Обработка фото. Файлы с эталонами для работы программы не нужны."""
import base64
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from detect import crop

MAX_BYTES = 25 * 1024**2
ENGINES = ('easyocr', 'baseline')
cv2.setNumThreads(2)


def decode(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Нужен непустой файл JPG или PNG размером до 25 МБ.')
    with Image.open(BytesIO(data), formats=('JPEG', 'PNG')) as img:
        if img.width * img.height > 26_000_000 or min(img.size) < 16:
            raise ValueError('Нужен кадр до 26 Мп со сторонами от 16 пикселей.')
        rgb = ImageOps.exif_transpose(img).convert('RGB')
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def jpeg(image):
    return cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()


def as_uri(image):
    return 'data:image/jpeg;base64,' + base64.b64encode(jpeg(image)).decode('ascii')


def annotate(frame, cars):
    out = frame.copy()
    pen = max(2, round(max(frame.shape[:2]) / 480))
    for car in reversed(cars):
        x1, y1, x2, y2 = car['box']
        blue, gold = (225, 96, 19), (25, 203, 255)
        cv2.rectangle(out, (x1,y1), (x2-1,y2-1), blue, pen)
        tag = str(car['id'])
        size, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, pen*0.34, pen)
        cv2.rectangle(out, (x1,y1), (x1+size[0]+4*pen,y1+size[1]+4*pen), blue, -1)
        cv2.putText(out, tag, (x1+2*pen,y1+size[1]+2*pen),
                    cv2.FONT_HERSHEY_SIMPLEX, pen*0.34, (255,255,255), pen, cv2.LINE_AA)
        if car['plate']:
            a,b,c,d = car['plate']['box']
            cv2.rectangle(out, (a,b), (c-1,d-1), gold, max(2,pen//2))
    return out


class Pipeline:
    def __init__(self, engine='easyocr'):
        self.detectors = {}
        self.readers = {}
        self.select(engine)

    def select(self, engine):
        """Загружаем каждую пару YOLO и EasyOCR при первом выборе режима."""
        if engine not in ENGINES:
            raise ValueError('Неизвестный режим распознавания')
        if engine not in self.readers:
            if engine == 'baseline':
                from baseline_detect import Detector
                from easy_reader import EasyReader as Reader
            else:
                from detect import Detector
                from ru_reader import PlateReader as Reader
            self.detectors[engine], self.readers[engine] = Detector(), Reader()
        self.engine = engine
        self.detector = self.detectors[engine]
        self.reader = self.readers[engine]

    def analyze(self, frame, pictures=True):
        start = perf_counter()
        cars = self.detector.vehicles(frame)
        for i, car in enumerate(cars, 1):
            car['id'] = i
            plate = self.detector.plate(frame, car['box'])
            car['plate'] = plate
            if plate is not None:
                plate.update(self.reader.recognize(frame, plate['box']))
                if pictures:
                    plate['crop'] = as_uri(crop(frame, plate['box']))
        result = dict(engine=self.engine, vehicles=cars, width=frame.shape[1], height=frame.shape[0])
        if pictures:
            result['image'] = as_uri(annotate(frame, cars))
        result['time_ms'] = round((perf_counter() - start) * 1000)
        return result
