"""Минимальные проверки на целевой сборке. Команда runtime/python.exe -B test_alpr.py"""
import unittest
from io import BytesIO
import numpy as np
from PIL import Image
from detect import ROOT, prepare
from recognition import normalize
from pipeline import decode, Pipeline


class TestALPR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = Pipeline()

    def test_format(self):
        self.assertEqual(normalize('M8O1X0197'), 'М801ХО197')
        self.assertEqual(normalize('В596ЕР35'), 'В596ЕР35')
        for s in ['A350999', 'ABC12345', 'A001ZZ99', '888', '']:
            self.assertEqual(normalize(s), '')

    def test_padding(self):
        img = np.zeros((300,600,3), np.uint8)
        blob, restore = prepare(img)
        self.assertEqual(blob.shape,(1,3,640,640))
        self.assertEqual(restore((0,160,640,480)), [0,0,600,300])
        smaller, restore = prepare(img, 320)
        self.assertEqual(smaller.shape, (1,3,640,640))
        self.assertEqual(restore((160,240,480,400)), [0,0,600,300])

    def test_empty(self):
        buf = BytesIO()
        Image.new('RGB',(480,320),'white').save(buf,'PNG')
        self.assertFalse(self.pipe.analyze(decode(buf.getvalue()))['vehicles'])
        with self.assertRaises((ValueError, OSError)):
            decode(b'invalid image')

    def test_real_photo(self):
        frame = decode((ROOT/'examples'/'xmas.jpg').read_bytes())
        result = self.pipe.analyze(frame)
        self.assertTrue(result['image'].startswith('data:image/jpeg;base64,'))
        first = result['vehicles'][0]
        self.assertEqual(first['plate']['text'],'М801ХО197')
        x,y,r,b = first['box']
        u,v,w,h = first['plate']['box']
        self.assertTrue(x<=u<w<=r and y<=v<h<=b)

    def test_hidden(self):
        frame = decode((ROOT/'examples'/'silver.jpg').read_bytes())
        result = self.pipe.analyze(frame, pictures=False)
        self.assertEqual(result['vehicles'][0]['plate']['text'],'')


if __name__ == '__main__':
    unittest.main(verbosity=2)
