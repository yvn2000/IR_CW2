import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLP import MLP
from RNN import RNN
from CTRNN import CTRNN
from SensorNormalizer import SensorNormalizer


class NetworkTests(unittest.TestCase):
    def test_sizes(self):
        for h in (3,5,8):
            for cls, expected in ((MLP,14*h+2),(RNN,14*h+2+h*h),(CTRNN,15*h+2+h*h)):
                self.assertEqual(cls(n_hidden=h).genome_size, expected)

    def test_mlp_reference(self):
        net = MLP(1,1,1)
        net.set_genome([.2,.1,.3,-.1])
        expected = np.tanh(.9*np.tanh(.6*.5+.2)-.2)
        np.testing.assert_allclose(net.step([.5]), [expected])

    def test_reset_and_bounds(self):
        rng = np.random.default_rng(42)
        inputs = rng.random((100,11))
        for cls in (MLP,RNN,CTRNN):
            net = cls()
            net.set_genome(rng.uniform(-1,1,net.genome_size))
            a = np.array([net.step(x) for x in inputs])
            net.reset()
            b = np.array([net.step(x) for x in inputs])
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.all(np.isfinite(a)) and np.all(np.abs(a)<=1))
            with self.assertRaises(ValueError):
                net.set_genome([2]*net.genome_size)

    def test_memory(self):
        for cls in (MLP,RNN,CTRNN):
            net = cls(1,1,1)
            genes = [1,0,1,0] if cls is MLP else [1,0,.5,1,0]
            if cls is CTRNN:
                genes += [-1]
            net.set_genome(genes)
            for _ in range(10):
                net.step([1])
            for _ in range(50):
                out = net.step([0])[0]
            if cls is MLP:
                self.assertEqual(out,0)
            else:
                self.assertGreater(out,.5)
            net.reset()
            self.assertEqual(net.step([0])[0],0)

    def test_ctrnn_euler(self):
        net = CTRNN(1,1,1)
        net.set_genome([1,0,0,1,0,-1])
        net.step([1])
        np.testing.assert_allclose(net.state,[1.5])
        net.step([0])
        np.testing.assert_allclose(net.state,[.75])

    def test_normalization(self):
        n = SensorNormalizer()
        np.testing.assert_allclose(n.normalize([67.19]*8,[846]*3),0)
        np.testing.assert_allclose(n.normalize([900]*8,[200]*3),1)
        np.testing.assert_allclose(n.normalize([433.595]*8,[573]*3),.5)
        for method in ('minmax','symmetric','sigmoid','tanh'):
            v = SensorNormalizer(method=method).normalize([400]*8,[600]*3)
            self.assertEqual(v.shape,(11,))
            self.assertTrue(np.all(np.abs(v)<=1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
