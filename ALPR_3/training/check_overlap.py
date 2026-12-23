"""Локальная сверка меток. Не выводит содержимое номеров."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = str.maketrans('АВЕКМНОРСТУХ', 'ABEKMHOPCTYX')
PLATE = re.compile(r'[ABEKMHOPCTYX][0-9]{3}[ABEKMHOPCTYX]{2}[0-9]{2,3}')


def normalize(text):
    s = re.sub(r'[\s-]', '', text.upper().translate(TABLE))
    if not PLATE.fullmatch(s):
        raise ValueError('Некорректный формат эталонной строки')
    return s


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {normalize(r['target']) for r in csv.DictReader(f) if r['target'].strip()}


def check(cache, paths):
    original, distorted, swapped = [
        np.load(cache / f'local_labels{i}.npy', allow_pickle=False) for i in range(3)
    ]
    if (len(original), len(distorted), len(swapped)) != (12000, 11000, 11000):
        raise ValueError('Неожиданные размеры обучающих данных')
    if not np.array_equal(original[:11000], distorted):
        raise ValueError('Искажения без перестановки не должны менять метки')
    training = set(map(normalize, original[:11000])) | set(map(normalize, swapped))
    validation = set(map(normalize, original[11000:]))
    if set(map(normalize, original)) != read_csv(HERE / 'index.csv'):
        raise ValueError('Набор исходных меток не соответствует индексу')
    n = len(training & validation)
    print('Обучение с перестановками и валидация, общих строк', n)
    # Одинаковая строка после перестановки букв не означает одинаковые пиксели.
    # Код возврата относится к внешней проверке и к первичному разделению.
    primary = len(set(map(normalize, original[:11000])) & validation)
    print('До перестановок, общих строк', primary)
    failed = bool(primary)
    for path in paths:
        targets = read_csv(path)
        a = len(training & targets)
        b = len(validation & targets)
        print(path.name, 'пересечений с обучением', a, 'с валидацией', b)
        failed |= bool(a or b)
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE)
    parser.add_argument('csv', type=Path, nargs='*',
                        default=[HERE.parent / 'report' / 'predictions.csv'])
    args = parser.parse_args()
    raise SystemExit(check(args.cache, args.csv))
