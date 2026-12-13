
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
    """validates neural network architectures and sensor normalization"""

    def test_sizes(self):
        """checks genome sizes for different architectures and hidden layer sizes"""

        for h in (3, 5, 8):

            #calculate the expected number of trainable parameters for each architecture
            for cls, expected in (
                (MLP, 14 * h + 2),
                (RNN, 14 * h + 2 + h * h),
                (CTRNN, 15 * h + 2 + h * h)
            ):
                self.assertEqual(
                    cls(n_hidden=h).genome_size,
                    expected
                )

    def test_mlp_reference(self):
        """compares the mlp output against a manually calculated reference"""

        net = MLP(1, 1, 1)

        net.set_genome([.2, .1, .3, -.1])

        #calculate the expected output using the scaled weights and biases
        expected = np.tanh(
            .9 * np.tanh(.6 * .5 + .2) - .2
        )

        np.testing.assert_allclose(
            net.step([.5]),
            [expected]
        )

    def test_reset_and_bounds(self):
        """checks deterministic resetting, output boundaries and genome validation"""

        rng = np.random.default_rng(42)

        #generate a reproducible sequence of sensory inputs
        inputs = rng.random((100, 11))

        for cls in (MLP, RNN, CTRNN):
            net = cls()

            net.set_genome(
                rng.uniform(-1, 1, net.genome_size)
            )

            #record the network response before resetting its internal state
            a = np.array([
                net.step(x) for x in inputs
            ])

            net.reset()

            #repeat the same input sequence after resetting
            b = np.array([
                net.step(x) for x in inputs
            ])

            #resetting should allow the same sequence of outputs to be reproduced exactly
            np.testing.assert_array_equal(a, b)

            #all network outputs should be finite and within the permitted range
            self.assertTrue(
                np.all(np.isfinite(a))
                and np.all(np.abs(a) <= 1)
            )

            #genomes containing values outside the permitted range should be rejected
            with self.assertRaises(ValueError):
                net.set_genome([2] * net.genome_size)

    def test_memory(self):
        """checks whether recurrent architectures retain activity after input removal"""

        for cls in (MLP, RNN, CTRNN):
            net = cls(1, 1, 1)

            #include a recurrent weight only for the recurrent architectures
            if cls is MLP:
                genes = [1, 0, 1, 0]
            else:
                genes = [1, 0, .5, 1, 0]

            #include the additional time constant gene required by the ctrnn
            if cls is CTRNN:
                genes += [-1]

            net.set_genome(genes)

            #stimulate the network to establish neural activity
            for _ in range(10):
                net.step([1])

            #remove the stimulus and observe whether activity is retained
            for _ in range(50):
                out = net.step([0])[0]

            #the feedforward network should not retain activity without input
            if cls is MLP:
                self.assertEqual(out, 0)

            #the recurrent networks should retain activity with these configured genomes
            else:
                self.assertGreater(out, .5)

            #resetting should remove the retained neural state
            net.reset()

            self.assertEqual(
                net.step([0])[0],
                0
            )

    def test_ctrnn_euler(self):
        """checks ctrnn state updates against manually calculated euler integration results"""

        net = CTRNN(1, 1, 1)

        net.set_genome([1, 0, 0, 1, 0, -1])

        #apply an input and verify the resulting increase in neural state
        net.step([1])

        np.testing.assert_allclose(
            net.state,
            [1.5]
        )

        #remove the input and verify the expected decay in neural state
        net.step([0])

        np.testing.assert_allclose(
            net.state,
            [.75]
        )

    def test_normalization(self):
        """checks sensor normalization values, clipping and output dimensions"""

        n = SensorNormalizer()

        #minimum proximity and white ground readings should normalize to zero
        np.testing.assert_allclose(
            n.normalize([67.19] * 8, [846] * 3),
            0
        )

        #readings beyond the normalization boundaries should be clipped
        np.testing.assert_allclose(
            n.normalize([900] * 8, [200] * 3),
            1
        )

        #readings halfway between the normalization boundaries should produce .5
        np.testing.assert_allclose(
            n.normalize([433.595] * 8, [573] * 3),
            .5
        )

        #verify the output dimensions and boundaries of every normalization method
        for method in ('minmax', 'symmetric', 'sigmoid', 'tanh'):
            v = SensorNormalizer(method=method).normalize(
                [400] * 8,
                [600] * 3
            )

            self.assertEqual(v.shape, (11,))
            self.assertTrue(np.all(np.abs(v) <= 1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
