"""Проверки EasyOCR и независимости двух режимов."""
import unittest
import numpy as np
from baseline_detect import Detector as BaselineDetector
from detect import ROOT, Detector
from easy_reader import EasyReader
from easy_reader import ALPHABET, MAIN, REGION, decode_ctc, vote, fields
from pipeline import Pipeline, decode


class TestEasy(unittest.TestCase):
    def test_ctc(self):
        # Веса english_g2. A имеет индекс 45, 7 имеет индекс 8.
        logits = np.eye(97)[[45, 45, 0, 8, 8, 0, 8, 8, 0, 8]]
        self.assertEqual(ALPHABET[45], 'A')
        self.assertEqual(decode_ctc(logits, MAIN), 'A777')
        self.assertEqual(decode_ctc(logits, REGION), '777')

    def test_agreement(self):
        self.assertEqual(vote(['77', '77', '', '777']), ('77', 2))
        self.assertEqual(vote(['77', '77', '777', '777']), ('', 0))
        self.assertEqual(vote(['', '']), ('', 0))

    def test_fields(self):
        stems, codes = fields(np.full((112, 520), 180, dtype=np.uint8))
        self.assertEqual((len(stems), len(codes)), (6, 6))
        self.assertTrue(all(x.size > 0 for x in stems + codes))

    def test_baseline_photo(self):
        pipe = Pipeline('baseline')
        self.assertIsInstance(pipe.detector, BaselineDetector)
        self.assertIsInstance(pipe.reader, EasyReader)
        self.assertEqual(list(pipe.detectors), ['baseline'])
        self.assertEqual(list(pipe.readers), ['baseline'])
        frame = decode((ROOT / 'examples/toyota.jpg').read_bytes())
        result = pipe.analyze(frame, False)
        self.assertEqual(result['engine'], 'baseline')
        plate = result['vehicles'][0]['plate']
        self.assertEqual(plate['text'], 'С051КО199')
        self.assertEqual(len(plate['main_readings']), 6)
        self.assertEqual(len(plate['region_readings']), 9)

    def test_independent_modes(self):
        from ru_reader import PlateReader
        pipe = Pipeline()
        self.assertEqual(pipe.engine, 'easyocr')
        self.assertEqual(list(pipe.detectors), ['easyocr'])
        self.assertEqual(list(pipe.readers), ['easyocr'])
        detector, reader = pipe.detector, pipe.reader
        self.assertIsInstance(detector, Detector)
        self.assertIsInstance(reader, PlateReader)
        pipe.select('baseline')
        old_detector, old_reader = pipe.detector, pipe.reader
        self.assertIsInstance(old_detector, BaselineDetector)
        self.assertIsInstance(old_reader, EasyReader)
        self.assertIsNot(old_detector, detector)
        self.assertIsNot(old_reader, reader)
        pipe.select('easyocr')
        self.assertIs(pipe.detector, detector)
        self.assertIs(pipe.reader, reader)
        pipe.select('baseline')
        self.assertIs(pipe.detector, old_detector)
        self.assertIs(pipe.reader, old_reader)
        with self.assertRaises(ValueError):
            pipe.select('invalid')
        self.assertEqual(pipe.engine, 'baseline')


if __name__ == '__main__':
    unittest.main(verbosity=2)
