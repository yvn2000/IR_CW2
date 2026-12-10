import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from TrainingProtocol import encode,decode,validate_sample
class ProtocolTests(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(decode(encode('prepare',2,genome=[0.,1.]))['genome'],[0.,1.])
    def test_version(self):
        with self.assertRaises(ValueError): decode(b'{"version":2,"kind":"start","trial":1}')
    def test_sample(self):
        p=dict(seq=0,ps=[0.]*8,gs=[0.]*3,wheels=[0.,6.28]); validate_sample(p,0)
        with self.assertRaises(ValueError): validate_sample(p,1)
        p['wheels'][1]=7
        with self.assertRaises(ValueError): validate_sample(p,0)
    def test_nonfinite(self):
        with self.assertRaises(ValueError): encode('sample',1,x=float('nan'))
if __name__=='__main__': unittest.main()
