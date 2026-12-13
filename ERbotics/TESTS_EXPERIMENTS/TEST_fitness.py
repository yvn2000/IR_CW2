
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from FitnessFunction import FitnessFunction
from MazeGeometry import MazeGeometry
from TrialEvaluator import TrialEvaluator


class Tests(unittest.TestCase):
    """validates maze geometry, trial evaluation and fitness calculations"""

    def test_geometry(self):
        """checks progress calculations and goal boundaries for both branches"""

        g = MazeGeometry()

        for target, d in [('left', -1), ('right', 1)]:

            #the starting position should have zero progress
            self.assertEqual(
                g.progress(.007, .35, target),
                0
            )

            #reaching the correct goal should produce maximum progress
            self.assertEqual(
                g.progress(d * .36, -.16, target),
                1
            )

            #entering the wrong branch should reduce progress
            self.assertLess(
                g.progress(-d * .36, -.16, target),
                g.progress(.0085, -.16, target)
            )

            #a position immediately before the goal boundary should not count as success
            self.assertEqual(
                g.goal(d * .359, -.16),
                ''
            )

    def test_recovery(self):
        """checks whether a robot can recover from entering the wrong branch"""

        t = TrialEvaluator('left')

        #simulate entering the wrong branch before recovering to the correct goal
        for x in (.13, .0, -.36):
            t.update(x, -.16, False, 0, 0, [0] * 8)

        self.assertEqual(t.reason, 'success')
        self.assertTrue(t.wrong_turn)
        self.assertEqual(t.wrong_entries, 1)

        #a completed trial should reject further updates
        with self.assertRaises(RuntimeError):
            t.update(0, 0, False, 0, 0, [0] * 8)

    def test_timeout_contact(self):
        """checks timeout handling and the measurement of separate contact episodes"""

        t = TrialEvaluator('left', limit=.128)

        #simulate two contact episodes separated by one contact-free timestep
        for c in (True, False, True, True):
            t.update(.007, .35, c, 0, 0, [0] * 8)

        m = t.metrics()

        self.assertEqual(m['reason'], 'timeout')
        self.assertEqual(m['contact_events'], 2)

        #three contact samples should total 96 milliseconds
        self.assertAlmostEqual(m['contact_seconds'], .096)

        #the longest continuous contact should last two timesteps
        self.assertAlmostEqual(m['longest_contact'], .064)

    def test_bounds(self):
        """checks fitness aggregation and scores for different trial outcomes"""

        f = FitnessFunction()

        #verify that aggregation accounts for performance in the weaker maze
        self.assertEqual(
            f.aggregate([130], [10]),
            40
        )

        self.assertEqual(
            f.aggregate([107.5], [107.5]),
            107.5
        )

        #construct an unsuccessful trial with partial progress
        m = dict(
            reason='timeout',
            elapsed=60,
            limit=60,
            max_progress=.4,
            final_progress=0,
            contact_seconds=0,
            behavior=0,
            wrong_turn=False
        )

        self.assertEqual(f.score(m)['fitness'], -6)

        #verify the additional penalty for reaching the wrong goal
        m.update(
            reason='wrong_goal',
            elapsed=15
        )

        self.assertEqual(f.score(m)['fitness'], -16)

        #verify the score for a successful trial involving a wrong turn and contact
        m.update(
            reason='success',
            wrong_turn=True,
            contact_seconds=3
        )

        self.assertAlmostEqual(
            f.score(m)['fitness'],
            124.5
        )

    def test_invalid(self):
        """checks whether invalid trial outcomes and coordinates are rejected"""

        with self.assertRaises(ValueError):
            FitnessFunction().score({'reason': 'invalid'})

        with self.assertRaises(ValueError):
            TrialEvaluator('left').update(
                float('nan'),
                0,
                False,
                0,
                0,
                [0] * 8
            )


if __name__ == '__main__':
    unittest.main()
