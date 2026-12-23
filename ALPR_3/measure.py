"""Оценка ALPR для одного заранее выбранного автомобиля на кадр.

summarize(rows) принимает словари с готовыми к сравнению строками target и text.
Пустой target означает, что знак ожидаемого формата отсутствует. Пустой text
означает отказ. Пробелы, регистр и алфавит здесь намеренно не исправляются.
Необязательные поля time_ms и iou принимают числа или текстовые числа из CSV.
Без измерения поле пропускают либо оставляют пустым. Для размеченного объекта,
который детектор пропустил, в iou следует передать ноль.
"""
import math
from statistics import mean, median


def levenshtein(reference, prediction):
    """Минимальное число замен, вставок и удалений с единичной стоимостью."""
    prev = list(range(len(prediction) + 1))
    for i, a in enumerate(reference, 1):
        curr = [i]
        for j, b in enumerate(prediction, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = curr
    return prev[-1]


def _ratio(num, den):
    return num / den if den else None


def _optional_number(row, field, index):
    value = row.get(field)
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Строка {index}, поле {field} должно быть числом") from exc
    if not math.isfinite(num) or num < 0 or (field == "iou" and num > 1):
        raise ValueError(f"Строка {index}, поле {field} вне допустимого диапазона")
    return num


def summarize(rows):
    """Возвращает JSON-совместимый словарь. Доли без знаменателя равны None.

    Подмена номера одновременно даёт один FP и один FN. Поэтому accuracy_all
    делится на число кадров, а не на сумму четырёх счётчиков. Coverage и
    coverage_all показывают долю непустых ответов на положительных и всех
    кадрах. Основа состоит из шести первых знаков, остальные задают регион.
    Поля stem_accuracy и region_accuracy относятся к выданным положительным
    ответам, суффикс _pos включает и отказы.

    CER делит сумму расстояний Левенштейна на суммарную длину эталонов.
    Отрицательные кадры не входят в CER, ложные ответы учитываются в FP.
    CER не округляется и при избытке вставок может превышать единицу.
    Пороги IoU описывают локализацию отдельно и не меняют оценки текста.
    """
    tp = tn = substitutions = rejected_pos = false_reads = 0
    stem_exact = region_exact = 0
    edits_issued = chars_issued = omitted_chars = 0
    times, overlaps = [], []
    for i, row in enumerate(rows, 1):
        target, text = row["target"], row["text"]
        if not isinstance(target, str) or not isinstance(text, str):
            raise TypeError(f"Строка {i}, target и text должны быть строками")
        ms = _optional_number(row, "time_ms", i)
        iou = _optional_number(row, "iou", i)
        if ms is not None:
            times.append(ms)
        if iou is not None:
            overlaps.append(iou)

        if not target:
            if text:
                false_reads += 1
            else:
                tn += 1
        elif not text:
            rejected_pos += 1
            omitted_chars += len(target)
        else:
            if text == target:
                tp += 1
            else:
                substitutions += 1
            chars_issued += len(target)
            edits_issued += levenshtein(target, text)
            stem_exact += len(target) >= 6 and target[:6] == text[:6]
            region_exact += len(target) > 6 and target[6:] == text[6:]

    fp = substitutions + false_reads
    fn = substitutions + rejected_pos
    issued_pos = tp + substitutions
    issued = issued_pos + false_reads
    positives = issued_pos + rejected_pos
    negatives = tn + false_reads
    n = positives + negatives
    chars_all = chars_issued + omitted_chars
    edits_all = edits_issued + omitted_chars
    hits50 = sum(x >= 0.50 for x in overlaps)
    hits75 = sum(x >= 0.75 for x in overlaps)
    return {
        "n": n, "positives": positives, "negatives": negatives,
        "issued": issued, "issued_pos": issued_pos,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "substitutions": substitutions, "rejected_pos": rejected_pos,
        "false_reads": false_reads,
        "accuracy_pos": _ratio(tp, positives),
        "accuracy_all": _ratio(tp + tn, n),
        "accuracy_issued_pos": _ratio(tp, issued_pos),
        "coverage": _ratio(issued_pos, positives),
        "coverage_all": _ratio(issued, n),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "edits_all": edits_all, "chars_all": chars_all,
        "edits_issued": edits_issued, "chars_issued": chars_issued,
        "cer_all": _ratio(edits_all, chars_all),
        "cer_issued": _ratio(edits_issued, chars_issued),
        "stem_exact": stem_exact, "region_exact": region_exact,
        "stem_accuracy": _ratio(stem_exact, issued_pos),
        "region_accuracy": _ratio(region_exact, issued_pos),
        "stem_accuracy_pos": _ratio(stem_exact, positives),
        "region_accuracy_pos": _ratio(region_exact, positives),
        "time_count": len(times),
        "mean_ms": mean(times) if times else None,
        "median_ms": median(times) if times else None,
        "min_ms": min(times, default=None), "max_ms": max(times, default=None),
        "iou_count": len(overlaps), "mean_iou": mean(overlaps) if overlaps else None,
        "iou50_count": hits50, "iou75_count": hits75,
        "iou50": _ratio(hits50, len(overlaps)),
        "iou75": _ratio(hits75, len(overlaps)),
    }
