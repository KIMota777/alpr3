"""Проверки разделения разметки и предсказаний на демонстрационных данных."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock

import numpy as np

from benchmark import evaluate, iou, statistics
from detect import ROOT
from pipeline import ENGINES


class TestDecision(unittest.TestCase):
    def test_overlap(self):
        box = (0, 0, 20, 20)
        self.assertEqual(iou(box, box), 1.0)
        self.assertEqual(iou(box, (20, 0, 30, 20)), 0.0)
        self.assertEqual(iou(box, (0, 0, 10, 20)), .5)

    def test_labels_do_not_reach_recognizer(self):
        # Подменяем только эталон. На вход должны поступить те же пиксели.
        for engine in ENGINES:
            with self.subTest(engine=engine):
                pipe = Mock(engine=engine)
                pipe.analyze.return_value = dict(vehicles=[], time_ms=1)
                sample = dict(file='xmas.jpg', group='demo', target='А123ВС77')
                row = evaluate(pipe, ROOT / 'examples', sample)
                other = dict(sample, target='В234ЕК78', x1=1, y1=1, x2=100, y2=20)
                another = evaluate(pipe, ROOT / 'examples', other)
                self.assertEqual(row['text'], '')
                self.assertEqual(another['text'], '')
                self.assertNotEqual(row['target'], another['target'])
                first, second = pipe.analyze.call_args_list
                for call in (first, second):
                    self.assertEqual(len(call.args), 1)
                    self.assertEqual(call.kwargs, {'pictures': False})
                np.testing.assert_array_equal(first.args[0], second.args[0])

    def test_changed_file(self):
        pipe = Mock()
        sample = dict(file='xmas.jpg', group='demo', sha256='0'*64, target='')
        with self.assertRaises(ValueError):
            evaluate(pipe, ROOT / 'examples', sample)
        pipe.analyze.assert_not_called()

    def test_newtest_separate_from_development(self):
        # Имена групп старого и нового протоколов проверяются на вымышленных строках.
        for engine in ENGINES:
            rows = [dict(group=g, engine=engine, vehicles=1, width=100,
                         target='А123ВС77', text='' if g == 'newtest' else 'А123ВС77')
                    for g in ('road', 'extra', 'blind', 'dated', 'newtest')]
            with redirect_stdout(StringIO()):
                stats = statistics(rows)
            self.assertEqual(stats['test']['n'], 2)
            self.assertEqual(stats['test']['tp'], 2)
            self.assertEqual(stats['newtest']['n'], 1)
            self.assertEqual(stats['newtest']['fn'], 1)
            self.assertEqual(stats['all']['n'], len(rows))
            self.assertEqual(stats['newtest']['engine'], engine)


if __name__ == '__main__':
    unittest.main()
