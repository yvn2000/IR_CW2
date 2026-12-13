
from pathlib import Path
import sys
import json
import itertools
import random

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

#make the implementations of all three approaches accessible
for folder in ('ERbotics', 'BBRbotics', 'neurobotics'):
    sys.path.insert(0, str(ROOT / folder))

from BBRController import BBRController
from NeuroboticsSNN import NeuroboticsSNN
from MLP import MLP
from SensorNormalizer import SensorNormalizer


#starting conditions defined by lateral displacement and heading offset
CONDITIONS = {
    'nominal': (0., 0.),
    'left': (-.01, 0.),
    'right': (.01, 0.),
    'heading_negative': (0., -5.),
    'heading_positive': (0., 5.)
}


def schedule(mode):
    """generates a reproducible evaluation schedule for the selected experimental mode"""

    if mode not in ('pilot', 'reset', 'full'):
        raise ValueError('unknown mode')

    #select starting conditions according to the evaluation mode
    if mode == 'pilot':
        conditions = ['nominal']

    elif mode == 'reset':
        conditions = ['nominal', 'left']

    else:
        conditions = list(CONDITIONS)

    #use repeated trials for the full comparative evaluation
    if mode == 'full':
        reps = 5

    else:
        reps = 1

    rows = []

    #evaluate every approach and maze using the same controlled starting conditions
    for a, m, c, r in itertools.product(
        ('BBR', 'ER', 'NR'),
        ('A', 'B'),
        conditions,
        range(reps)
    ):

        rows.append(
            dict(
                approach=a,
                maze=m,
                condition=c,
                repetition=r,
                x_offset=CONDITIONS[c][0],
                heading_offset=CONDITIONS[c][1]
            )
        )

    if mode == 'full':

        #generate reproducible random heading perturbations shared across all approaches and mazes
        for r in range(20):

            yaw = float(
                np.random.RandomState(1000 + r).uniform(-5, 5)
            )

            for a, m in itertools.product(
                ('BBR', 'ER', 'NR'),
                ('A', 'B')
            ):

                rows.append(
                    dict(
                        approach=a,
                        maze=m,
                        condition='random_heading',
                        repetition=r,
                        x_offset=0.,
                        heading_offset=yaw
                    )
                )

    #shuffle deterministically to reduce systematic order effects
    random.Random(42).shuffle(rows)

    return rows


class Adapter:
    """provides a common initialization and execution interface for the three navigation approaches"""

    def __init__(self, approach):
        """initializes the selected final controller and resets its internal state"""

        self.approach = approach

        if approach == 'BBR':

            self.model = BBRController(
                ground_threshold=.5
            )

        elif approach == 'NR':

            self.model = NeuroboticsSNN()

        elif approach == 'ER':

            #load the selected evolved genome and its associated network configuration
            config = json.loads(
                (ROOT / 'controllers/ER_final/genome.json').read_text()
            )

            self.model = MLP(**config['network'])
            self.model.set_genome(config['genome'])

            #use the same sensor normalization configuration used by the evolved controller
            self.normalizer = SensorNormalizer(
                **config['normalizer']
            )

        else:

            raise ValueError('unknown approach')

        #ensure that each controller begins without retained internal state
        self.model.reset()

    def step(self, ps, gs):
        """processes raw sensor readings and returns the left and right wheel commands"""

        #the evolved network requires normalized inputs and output scaling
        if self.approach == 'ER':
            return np.clip(self.model.step(self.normalizer.normalize(ps, gs)), -1, 1) * 6.28

        #bbr and nr already return wheel velocities in radians per second
        return self.model.step(ps, gs)[:2]
