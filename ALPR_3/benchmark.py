"""Оценка основной машины по одному эталону на кадр."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from detect import ROOT, area
from measure import summarize
from pipeline import ENGINES, Pipeline, decode

COORDS = ('x1', 'y1', 'x2', 'y2')


def iou(a, b):
    overlap = area((max(a[0], b[0]), max(a[1], b[1]),
                    min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def examples():
    boxes = {r['file']: r for r in load(ROOT / 'plates.csv')}
    for row in load(ROOT / 'metadata.csv'):
        name = row['file']
        control = row['set'] == 'control'
        yield dict(boxes.get(name, {}), file=name,
                   target='' if control else row['number_ru'],
                   group='control' if control else 'demo')


def evaluate(pipe, folder, sample):
    data = (folder / sample['file']).read_bytes()
    signature = hashlib.sha256(data).hexdigest()
    if sample.get('sha256') and signature != sample['sha256']:
        raise ValueError(f"Файл изменился: {sample['file']}")
    result = pipe.analyze(decode(data), pictures=False)
    cars = result['vehicles']
    plate = (cars[0].get('plate') or {}) if cars else {}
    box = plate.get('box', (0, 0, 0, 0))
    truth = sample['target']
    overlap = ''
    if all(sample.get(k) for k in COORDS):
        overlap = iou(tuple(int(sample[k]) for k in COORDS), box)
    return dict(group=sample['group'], file=sample['file'], target=truth,
                text=plate.get('text', ''),
                engine=pipe.engine, raw_main=plate.get('raw_main', ''),
                raw_region=plate.get('raw_region', ''),
                rectified=plate.get('rectified', ''), matches=plate.get('matches', ''),
                score_ocr=plate.get('score_ocr'), decision=plate.get('decision', 'miss'),
                vehicles=len(cars), car_score=cars[0]['score'] if cars else '',
                plate_score=plate.get('score', ''), width=box[2]-box[0],
                height=box[3]-box[1], iou=overlap, time_ms=result['time_ms'],
                pred_x1=box[0], pred_y1=box[1], pred_x2=box[2], pred_y2=box[3],
                sha256=signature)


def statistics(rows):
    groups = {r['group']: [x for x in rows if x['group'] == r['group']] for r in rows}
    # Исторический ключ test объединяет 168 кадров разработки. Новая проверка
    # хранится отдельно под ключом newtest и в эти 168 кадров не входит.
    groups['test'] = [r for r in rows if r['group'] in ('road', 'extra')]
    groups['positive'] = [r for r in rows if r['target']]
    groups['all'] = rows
    results = {}
    for key, subset in groups.items():
        if not subset:
            continue
        stats = summarize(subset)
        stats['engine'] = subset[0]['engine']
        stats['vehicles_found'] = sum(int(r['vehicles']) > 0 for r in subset)
        stats['plates_found'] = sum(int(r['width']) > 0 for r in subset)
        stats['targets'] = {'precision': 0.90, 'recall': 0.80, 'f1': 0.85, 'cer_all': 0.20}
        stats['met'] = {k: (None if stats[k] is None else
                            stats[k] <= v if k == 'cer_all' else stats[k] >= v)
                        for k, v in stats['targets'].items()}
        print(key, 'n', stats['n'], 'TP/FP/FN/TN',
              *(stats[k] for k in ('tp','fp','fn','tn')),
              'f1', stats['f1'], 'acc', stats['accuracy_all'])
        results[key] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=ENGINES, default='easyocr',
                        help='easyocr — улучшенный режим, baseline — исходный')
    parser.add_argument('--road', type=Path, help='Каталог с labels.csv и кадрами AUTO.RIA')
    parser.add_argument('--extra', type=Path, help='Каталог новых снимков Wikimedia и labels.csv')
    parser.add_argument('--blind', type=Path, help='Прежняя проверка на 94 кадрах')
    parser.add_argument('--dated', type=Path, help='Серия с подтверждёнными датами')
    parser.add_argument('--newtest', type=Path, help='Новая контрольная серия с labels.csv')
    parser.add_argument('--full', action='store_true', help='Все серии из папки data и демонстрации')
    parser.add_argument('--csv', type=Path, help='Только пересчёт из готового CSV')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--only-new', action='store_true',
                        help='Исключить демонстрационные и контрольные примеры из examples')
    args = parser.parse_args()
    if args.csv:
        rows = load(args.csv)
        engines = {r.get('engine') for r in rows}
        if len(engines) != 1 or not engines.issubset(ENGINES):
            parser.error('Для расчёта нужен непустой протокол одного режима EasyOCR')
        args.engine = rows[0]['engine']
    args.out = args.out or ROOT / 'results' / args.engine
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.csv:
        samples = [] if args.only_new else [(ROOT/'examples', r) for r in examples()]
        for group in ('road', 'extra', 'blind', 'dated', 'newtest'):
            folder = getattr(args, group)
            if args.full and not folder:
                folder = ROOT/'data'/group
            if folder:
                if not (folder/'labels.csv').is_file():
                    parser.error(f'Не найдена разметка {folder / "labels.csv"}')
                samples.extend((folder, dict(r, group=group)) for r in load(folder/'labels.csv'))
        if not samples:
            parser.error('Нет фотографий для оценки')
        pipe = Pipeline(args.engine)
        rows = []
        with (args.out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
            for i, (folder, sample) in enumerate(samples, 1):
                row = evaluate(pipe, folder.resolve(), sample)
                if i == 1:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                if i % 20 == 0:
                    f.flush()
                    print(f'{i} / {len(samples)}', flush=True)
    data = statistics(rows)
    (args.out/'summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()

