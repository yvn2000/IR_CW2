
import sys
import tempfile
import unittest
import json
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ExperimentRunner import run_experiment


class TestRunner(unittest.TestCase):
    """validates experiment resumption and reproducibility after interruptions"""

    def test_resume(self):
        """checks whether an interrupted experiment resumes without changing its results"""

        #configure a small experiment to test the runner without requiring webots
        config = dict(
            ga=dict(
                population_size=3,
                elite=1,
                final_generation=2
            ),
            limit=5
        )

        calls = []

        def evaluate(trial, maze, arch, genome, limit, net, norm, detail, key):
            """simulates a deterministic trial evaluation"""

            calls.append(key)

            return dict(
                maze=maze,
                fitness=float(genome.sum()) * (1 if maze == 'A' else -1),
                S=0
            )

        #use separate temporary directories for interrupted and uninterrupted experiments
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:

            def interrupted(*args):
                """simulates an interruption after seven completed evaluations"""

                if len(calls) == 7:
                    raise RuntimeError('simulated interruption')

                return evaluate(*args)

            #verify that the experiment stops after the simulated interruption
            with self.assertRaises(RuntimeError):
                run_experiment(config, a, interrupted)

            self.assertEqual(len(calls), 7)

            #resume the interrupted experiment using its saved results
            run_experiment(config, a, evaluate)

            #all eighteen evaluations should be completed without repeating any trial
            self.assertEqual(len(calls), 18)
            self.assertEqual(len(set(calls)), 18)

            #run an uninterrupted experiment using the same configuration
            run_experiment(config, b, evaluate)

            #compare the evolutionary history, best genome and final population
            for name in (
                'history.json',
                'best_genome.json',
                'generation_0002/population.json'
            ):
                self.assertEqual(
                    json.loads((Path(a) / name).read_text()),
                    json.loads((Path(b) / name).read_text())
                )

            #resuming an existing experiment with a modified configuration should fail
            with self.assertRaises(ValueError):
                run_experiment(
                    dict(config, limit=6),
                    a,
                    evaluate
                )


if __name__ == '__main__':
    unittest.main()
