
import unittest
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from TrainingProtocol import encode, decode, validate_sample


class ProtocolTests(unittest.TestCase):
    """validates communication encoding, decoding and sample validation"""

    def test_roundtrip(self):
        """checks whether encoding and decoding preserve the original message data"""

        self.assertEqual(
            decode(
                encode('prepare', 2, genome=[0., 1.])
            )['genome'],
            [0., 1.]
        )

    def test_version(self):
        """checks whether unsupported protocol versions are rejected"""

        with self.assertRaises(ValueError):
            decode(b'{"version":2,"kind":"start","trial":1}')

    def test_sample(self):
        """checks sample validation, sequence ordering and wheel velocity boundaries"""

        #construct a valid sample containing sensor readings and wheel commands
        p = dict(
            seq=0,
            ps=[0.] * 8,
            gs=[0.] * 3,
            wheels=[0., 6.28]
        )

        validate_sample(p, 0)

        #reject samples that do not match the expected sequence number
        with self.assertRaises(ValueError):
            validate_sample(p, 1)

        #reject wheel commands exceeding the permitted velocity
        p['wheels'][1] = 7

        with self.assertRaises(ValueError):
            validate_sample(p, 0)

    def test_nonfinite(self):
        """checks whether non-finite numerical values are rejected during encoding"""

        with self.assertRaises(ValueError):
            encode(
                'sample',
                1,
                x=float('nan')
            )


if __name__ == '__main__':
    unittest.main()
