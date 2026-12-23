"""Автономные проверки вычисления метрик. Запуск python -B test_measure.py."""
import json
import unittest

from measure import levenshtein, summarize


def sample(target="", text="", **fields):
    return dict(target=target, text=text, **fields)


class TestMetrics(unittest.TestCase):
    def test_distance(self):
        for a, b, d in [("", "", 0), ("А", "", 1), ("О001ТК97", "О001ТК197", 1),
                        ("М801ХО197", "М801ХО499", 2), ("kitten", "sitting", 3)]:
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein(a, b), d)
                self.assertEqual(levenshtein(b, a), d)

    def test_confusion_counts_and_frame_denominator(self):
        s = summarize(iter([
            sample("М801ХО197", "М801ХО197"),
            sample("С051КО199", "С051КО499"),
            sample("В596ЕР35"),
            sample("", "А451СО797"),
            sample(),
        ]))
        self.assertEqual((s["n"], s["positives"], s["negatives"]), (5, 3, 2))
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"]), (1, 2, 2, 1))
        self.assertEqual((s["substitutions"], s["rejected_pos"], s["false_reads"]),
                         (1, 1, 1))
        self.assertEqual(s["accuracy_pos"], 1/3)
        self.assertEqual(s["accuracy_all"], 2/5)
        self.assertEqual(s["accuracy_issued_pos"], 1/2)
        self.assertEqual(s["coverage"], 2/3)
        self.assertEqual(s["coverage_all"], 3/5)
        for field in ("precision", "recall", "f1"):
            self.assertEqual(s[field], 1/3)
        self.assertEqual(s["cer_issued"], 1/18)
        self.assertEqual(s["cer_all"], 9/26)
        self.assertEqual((s["stem_accuracy"], s["region_accuracy"]), (1, 1/2))
        self.assertEqual((s["stem_accuracy_pos"], s["region_accuracy_pos"]), (2/3, 1/3))
        self.assertEqual(json.loads(json.dumps(s, allow_nan=False)), s)

    def test_substitution_only(self):
        s = summarize([sample("А451СО797", "А451СХ797")])
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"]), (0, 1, 1, 0))
        self.assertEqual(s["f1"], 0)
        self.assertEqual((s["stem_accuracy"], s["region_accuracy"]), (0, 1))

    def test_rejection_only(self):
        s = summarize([sample("В596ЕР35")])
        self.assertEqual((s["fn"], s["fp"], s["f1"]), (1, 0, 0))
        self.assertEqual(s["cer_all"], 1)
        self.assertEqual(s["coverage"], 0)
        for field in ("precision", "cer_issued", "region_accuracy", "stem_accuracy"):
            self.assertIsNone(s[field])

    def test_negatives(self):
        s = summarize([sample(), sample("", "В596ЕР35")])
        self.assertEqual((s["accuracy_all"], s["coverage_all"]), (0.5, 0.5))
        self.assertEqual((s["false_reads"], s["substitutions"]), (1, 0))
        self.assertEqual(s["precision"], 0)
        for field in ("recall", "accuracy_pos", "coverage", "cer_all", "cer_issued"):
            self.assertIsNone(s[field])
        self.assertIsNone(summarize([sample()])["f1"])

    def test_empty(self):
        s = summarize([])
        self.assertEqual(s["n"], 0)
        for field in ("accuracy_all", "f1", "precision", "cer_all", "mean_ms",
                      "median_ms", "min_ms", "max_ms", "iou50", "iou75", "mean_iou"):
            self.assertIsNone(s[field])

    def test_iou_boundaries_and_time(self):
        s = summarize([sample(iou=0, time_ms=0), sample(iou="0.50", time_ms="10"),
                       sample(iou=.75, time_ms=20), sample(iou=1, time_ms=70),
                       sample(iou=None, time_ms=""), sample()])
        self.assertEqual((s["time_count"], s["iou_count"]), (4, 4))
        self.assertEqual((s["min_ms"], s["mean_ms"], s["median_ms"], s["max_ms"]),
                         (0, 25, 15, 70))
        self.assertEqual((s["iou50"], s["iou75"], s["mean_iou"]), (0.75, 0.5, 2.25/4))

    def test_invalid_inputs(self):
        for row in [sample(iou=1.1), sample(iou=-1), sample(iou="nan"),
                    sample(time_ms=-1), sample(time_ms="inf"), sample(time_ms="abc")]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([row])
        with self.assertRaises(TypeError):
            summarize([sample(text=None)])


if __name__ == "__main__":
    unittest.main()
