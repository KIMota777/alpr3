"""Загрузка контрольных фотографий AUTO.RIA в images/ рядом с labels.csv.

Python 3.9+, без сторонних пакетов. Повторный запуск проверяет SHA-256.
Фото © 2018–2024 ARS Online OU, https://creativecommons.org/licenses/by/4.0/
Исходные рамки YOLO и фото получены из test.zip. Текст переписан вручную.
"""
import csv
import hashlib
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SOURCE = 'https://huggingface.co/datasets/str2hex/Car_plate_detecting_dataset'
REVISION = 'b31c638b8278d18b715a1694b4d2cf2a0388ff15'
URL = f'{SOURCE}/resolve/{REVISION}/test.zip'
LENGTH = 566170665
# SHA-256 полного ZIP по метаданным LFS: 346a96dca0c43a7aba87fbfc195b19fa6722dffcb6f1ec530da2045243fb9621
START = 61126940  # начало 261-го снимка

TAIL = 1200000   # каталог и разметка YOLO


def fetch(begin, end):
    req = Request(URL, headers={'User-Agent': 'ALPR-University-Project/1.0',
                                'Range': f'bytes={begin}-{end-1}'})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=90) as fp:
                expected = f'bytes {begin}-{end-1}/{LENGTH}'
                if fp.status != 206 or fp.headers.get('Content-Range') != expected:
                    raise IOError('Сервер не подтвердил диапазон или архив изменился.')
                data = fp.read(end - begin)
            if len(data) != end - begin:
                raise IOError('Неполный ответ сервера.')
            return data
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


class PartialArchive:
    """Доступ к фрагменту и концу неизменяемого ZIP без загрузки середины."""

    def __init__(self):
        self.pos = 0
        self.tail = fetch(LENGTH - TAIL, LENGTH)
        self.head_end = START
        self.head = bytearray()
        with ZipFile(self) as archive:
            photos = [x for x in archive.infolist() if x.filename.startswith('test/images/') and not x.is_dir()]
            if len(photos) != 2564 or photos[260].header_offset != START:
                raise IOError('Изменился исходный архив')
            self.head_end = photos[360].header_offset
        self.pos = 0
        for start in range(START, self.head_end, 10_000_000):
            self.head.extend(fetch(start, min(start + 10_000_000, self.head_end)))
            print(f'{len(self.head) + TAIL:,} / {self.head_end - START + TAIL:,} bytes', flush=True)

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, LENGTH)[whence] + offset
        return self.pos

    def read(self, n=-1):
        a = self.pos
        b = LENGTH if n < 0 else min(a + n, LENGTH)
        if START <= a <= b <= self.head_end:
            data = bytes(self.head[a-START:b-START])
        elif LENGTH - TAIL <= a <= b <= LENGTH:
            data = self.tail[a - LENGTH + TAIL:b - LENGTH + TAIL]
        else:
            raise IOError('Запрошены данные вне фото 261–360 и каталога.')
        self.pos = b
        return data


def largest_box(annotations, width, height):
    boxes = []
    for line in annotations.splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append((round((cx-w/2)*width), round((cy-h/2)*height),
                      round((cx+w/2)*width), round((cy+h/2)*height)))
    return max(boxes, key=lambda a: (a[2]-a[0])*(a[3]-a[1]))


def verify(raw, item):
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError(f"SHA-256 mismatch: {item['file']}")


def run():
    with (ROOT / 'labels.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    dest = ROOT / 'images'
    dest.mkdir(exist_ok=True)
    missing = []
    for item in rows:
        key = Path(item['member']).stem
        # У части файлов JPEG и PNG в архиве расширение .bmp. Сами байты не меняются.
        if not key.isdigit() or item['file'] not in (f'images/{key}.jpg', f'images/{key}.png'):
            raise ValueError('Некорректное имя фотографии.')
        path = ROOT / item['file']
        if path.is_file():
            verify(path.read_bytes(), item)
        else:
            missing.append((item, path))
    if missing:
        with ZipFile(PartialArchive()) as z:
            names = [name for name in z.namelist() if name.startswith('test/images/')
                     and not name.endswith('/')][:360]
            for item, path in missing:
                if names[int(item['index']) - 1] != item['member']:
                    raise ValueError('Порядок фотографий не совпадает с исходным.')
                raw = z.read(item['member'])
                verify(raw, item)
                labels = z.read('test/labels/' + path.stem + '.txt').decode()
                box = largest_box(labels, int(item['width']), int(item['height']))
                if box != tuple(int(item[k]) for k in ('x1','y1','x2','y2')):
                    raise ValueError(f'Box mismatch: {path.name}')
                with path.open('xb') as f:
                    f.write(raw)
    print(f'Checked {len(rows)} photos, downloaded {len(missing)}.')


if __name__ == '__main__':
    run()

