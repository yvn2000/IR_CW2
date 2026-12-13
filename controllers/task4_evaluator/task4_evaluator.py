
#integrated group evaluator: shared robot adapter and synchronized telemetry
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Task4botics'))

from Evaluation import schedule
from TrainingProtocol import encode, drain, tick, validate_sample
from MazeGeometry import MazeGeometry
from TrialEvaluator import TrialEvaluator


MS = 32
DT = .032

START = [.007, 0, .35]

ROT = [
    -.5773502691896258,
    .5773502691896258,
    .5773502691896258,
    2.09
]


def atomic_json(path, data):
    """writes json data through a temporary file to avoid incomplete results"""

    tmp = path.with_suffix('.tmp')

    tmp.write_text(
        json.dumps(data, allow_nan=False),
        encoding='utf-8'
    )

    os.replace(tmp, path)


def save_csv(path, rows):
    """saves csv results using atomic file replacement"""

    tmp = path.with_suffix('.tmp')

    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))

        w.writeheader()
        w.writerows(rows)

    os.replace(tmp, path)


def rotation_with_yaw(axis_angle, yaw):
    """applies a world-relative heading offset to an axis-angle rotation"""

    if yaw == 0:
        return list(axis_angle)

    # Turn a Webots rotation (x, y, z, angle) by yaw radians about the world vertical (y) axis.
    axis = np.array(axis_angle[:3], dtype=float)
    axis = axis / np.linalg.norm(axis)

    angle = float(axis_angle[3])

    #construct the skew-symmetric matrix of the normalized rotation axis
    k = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])

    #convert the original axis-angle orientation into a rotation matrix
    r0 = (
        np.eye(3)
        + math.sin(angle) * k
        + (1 - math.cos(angle)) * (k @ k)
    )

    c, s = math.cos(yaw), math.sin(yaw)

    #construct the rotation matrix for the heading perturbation
    ry = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

    r = ry @ r0

    #recover the rotation angle while protecting against numerical rounding errors
    new_angle = math.acos(
        max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    )

    if new_angle < 1e-9:
        return [0.0, 1.0, 0.0, 0.0]

    #convert the combined rotation matrix back into axis-angle representation
    new_axis = np.array([
        r[2, 1] - r[1, 2],
        r[0, 2] - r[2, 0],
        r[1, 0] - r[0, 1]
    ]) / (2 * math.sin(new_angle))

    return [
        float(new_axis[0]),
        float(new_axis[1]),
        float(new_axis[2]),
        float(new_angle)
    ]


def wilson_interval(successes, n, z=1.96):
    """calculates confidence interval bounds for a success proportion"""

    # 95% Wilson score interval for a proportion
    if n == 0:
        return (float("nan"), float("nan"))

    p = successes / n

    den = 1 + z * z / n

    centre = (p + z * z / (2 * n)) / den

    half = (
        z * math.sqrt(
            p * (1 - p) / n + z * z / (4 * n * n)
        ) / den
    )

    return (
        max(0.0, centre - half),
        min(1.0, centre + half)
    )


def mean_std(values):
    """calculates the mean and sample standard deviation of valid values"""

    #exclude nan values before calculating descriptive statistics
    values = [v for v in values if v == v]

    if not values:
        return (float("nan"), float("nan"))

    return (
        float(np.mean(values)),
        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    )


def point_of(p):
    """retrieves contact coordinates using the available webots contact api"""

    if hasattr(p, "getPoint"):
        return tuple(p.getPoint())

    return tuple(p.point)


class Evaluator:
    """evaluates all three robotic approaches under shared experimental conditions"""

    def __init__(self):
        from controller import Supervisor

        self.sup = Supervisor()

        if self.sup.getBasicTimeStep() != MS:
            raise RuntimeError('expected 32 ms timestep')

        self.robot = self.sup.getFromDef('Controller')
        self.mark = self.sup.getFromDef('Mark')

        #initialize communication with the shared robot adapter
        self.rx = self.sup.getDevice('receiver')
        self.tx = self.sup.getDevice('emitter')

        self.rx.enable(MS)

        self.poses = {}
        self.geometry = MazeGeometry()

        #generate the trial schedule for the requested evaluation mode
        self.mode = os.environ.get('TASK4_MODE', 'pilot')
        self.plan = schedule(self.mode)

        self.output = Path(
            os.environ.get(
                'TASK4_RUN_DIR',
                str(
                    ROOT
                    / 'Task4botics'
                    / 'RESULTS'
                    / time.strftime('%Y%m%d_%H%M%S')
                )
            )
        )

        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'traces').mkdir(exist_ok=True)

    def _step(self):
        """advances the simulation and records the physical state for each tick"""

        if self.sup.step(MS) == -1:
            raise RuntimeError('simulation ended')

        now = tick(self.sup, DT)

        x, y, z = self.robot.getPosition()

        raw = [
            list(point_of(p))
            for p in self.robot.getContactPoints(True)
        ]

        #record the actual settled axis-angle orientation without assuming a forward axis
        heading = list(
            self.robot.getField('rotation').getSFRotation()
        )

        #associate physical measurements with the corresponding telemetry tick
        self.poses[now] = (
            x,
            z,
            self.geometry.geometric_contact(raw),
            self.robot.getVelocity()[4] * DT,
            heading
        )

        #retain only recent physical states to limit memory usage
        for k in list(self.poses):
            if k < now - 16:
                del self.poses[k]

        return list(drain(self.rx))

    def send(self, kind, trial, **fields):
        """encodes and transmits a message to the robot adapter"""

        self.tx.send(encode(kind, trial, **fields))

    def wait(self, kind, trial):
        """waits for the requested response belonging to the current trial"""

        for _ in range(100):
            for p in self._step():
                if p['trial'] == trial:

                    if p['kind'] == 'error':
                        raise RuntimeError(p['message'])

                    if p['kind'] == kind:
                        return p

        raise TimeoutError(kind)

    def run_trial(self, i, c):
        """executes one scheduled trial and calculates its performance metrics"""

        #prepare a fresh instance of the selected robotic approach
        self.send(
            'prepare',
            i,
            approach=c['approach']
        )

        self.wait('ready', i)

        #configure marker visibility according to the selected maze
        self.mark.getField('translation').setSFVec3f([
            .01,
            -.1 if c['maze'] == 'A' else -.0249,
            .193
        ])

        #apply the scheduled lateral position perturbation
        self.robot.getField('translation').setSFVec3f([
            START[0] + c['x_offset'],
            0,
            START[2]
        ])

        #apply the scheduled heading perturbation
        self.robot.getField('rotation').setSFRotation(
            rotation_with_yaw(
                ROT,
                math.radians(c['heading_offset'])
            )
        )

        self.robot.resetPhysics()

        #allow identical stationary settling before every trial
        for _ in range(32):
            self._step()

        self.send('start', i)
        started = self.wait('started', i)

        #record the actual initial pose after settling
        x, z, _, _, _ = self.poses[started['tick']]

        initial = [x, z]
        heading = self.poses[started['tick']][4]

        ev = TrialEvaluator(
            'left' if c['maze'] == 'A' else 'right',
            limit=60,
            start=(x, z)
        )

        rows = []

        onset = None
        effort = 0.
        idle = 0

        begin = time.perf_counter()

        while not ev.reason:
            idle += 1

            for p in self._step():

                #ignore telemetry belonging to other trials
                if p['trial'] != i:
                    continue

                if p['kind'] == 'error':
                    raise RuntimeError(p['message'])

                if p['kind'] != 'sample':
                    continue

                seq = len(rows)

                validate_sample(p, seq)

                #ensure the telemetry matches the corresponding simulation interval
                if (
                    p['tick'] != started['tick'] + seq + 1
                    or p['tick'] not in self.poses
                ):
                    raise RuntimeError('timing mismatch')

                x, z, contact, yaw, _ = self.poses[p['tick']]

                l, r = p['wheels']

                ev.update(
                    x,
                    z,
                    contact,
                    l,
                    r,
                    p['ps'],
                    yaw
                )

                #identify the first sample with at least five millimetres of displacement
                if (
                    onset is None
                    and math.hypot(
                        x - initial[0],
                        z - initial[1]
                    ) >= .005
                ):
                    onset = (seq + 1) * DT

                #integrate the absolute commanded wheel velocities over time
                effort += (abs(l) + abs(r)) * DT

                #record synchronized movement, contact, timing and sensor measurements
                rows.append(dict(
                    seq=seq,
                    tick=p['tick'],
                    x=x,
                    z=z,
                    contact=int(contact),
                    left=l,
                    right=r,
                    update_ns=p['update_ns'],
                    **{
                        f'ps{k}': v
                        for k, v in enumerate(p['ps'])
                    },
                    **{
                        f'gs{k}': v
                        for k, v in enumerate(p['gs'])
                    }
                ))

                idle = 0

                if ev.reason:
                    break

            if idle > 100:
                raise TimeoutError('sample timeout')

        #stop the robot before saving the completed trial
        self.send('stop', i)
        self.wait('stopped', i)

        save_csv(
            self.output / 'traces' / f'trial_{i:03d}.csv',
            rows
        )

        ns = np.array([r['update_ns'] for r in rows])

        metrics = ev.metrics()

        #combine navigation outcomes with movement and computational measurements
        return dict(
            trial=i,
            **c,
            start_x=initial[0],
            start_z=initial[1],
            start_rotation=heading,
            samples=len(rows),
            **metrics,

            success=int(ev.reason == 'success'),

            clean_success=int(
                ev.reason == 'success'
                and metrics['contact_seconds'] == 0
            ),

            wheel_effort=effort,
            motion_onset_s=onset,

            time_since_onset_s=(
                metrics['elapsed'] - onset
                if onset is not None else None
            ),

            mean_update_us=float(ns.mean() / 1000),
            std_update_us=float(ns.std() / 1000),
            median_update_us=float(np.median(ns) / 1000),
            p95_update_us=float(np.percentile(ns, 95) / 1000),

            real_seconds=time.perf_counter() - begin
        )

    def _source_hashes(self):
        """generates file fingerprints to detect changes between evaluation runs"""

        paths = []

        #include the source files belonging to all three robotic approaches
        for folder in (
            'BBRbotics',
            'ERbotics',
            'neurobotics',
            'Task4botics'
        ):
            paths.extend((ROOT / folder).glob('*.py'))

        paths.extend([
            Path(__file__),
            ROOT / 'controllers/task4_robot/task4_robot.py',
            ROOT / 'controllers/ER_final/genome.json'
        ])

        paths.extend((ROOT / 'worlds').glob('*'))

        #hash the file contents rather than relying on filenames or modification times
        return {
            str(p.relative_to(ROOT)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sorted(paths)
            if p.is_file()
        }

    def evaluate(self):
        """executes or resumes the evaluation schedule and summarizes its results"""

        #record the complete evaluation configuration and source fingerprints
        manifest = dict(
            mode=self.mode,
            plan=self.plan,
            limit=60,
            dt=DT,
            settle_steps=32,
            source_hashes=self._source_hashes()
        )

        path = self.output / 'config.json'

        #prevent resuming an evaluation with modified code or experimental conditions
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('configuration mismatch')

        atomic_json(path, manifest)

        results = []

        self.sup.simulationSetMode(
            self.sup.SIMULATION_MODE_FAST
        )

        for i, c in enumerate(self.plan, 1):
            path = self.output / f'trial_{i:03d}.json'

            #reuse completed trials only when their corresponding traces are available
            if path.exists():
                result = json.loads(path.read_text())

                if not (
                    self.output / 'traces' / f'trial_{i:03d}.csv'
                ).exists():
                    raise RuntimeError('missing saved trace')

            else:
                result = self.run_trial(i, c)

                atomic_json(path, result)

            results.append(result)

            #update the combined results after each completed trial
            save_csv(
                self.output / 'trials.csv',
                results
            )

            print(
                f"{i}/{len(self.plan)} "
                f"{c['approach']} "
                f"{c['maze']} "
                f"{c['condition']} "
                f"{result['reason']} "
                f"{result['elapsed']:.3f}s",
                flush=True
            )

        summary = []

        #summarize each robotic approach under the three evaluation groups
        for a in ('BBR', 'ER', 'NR'):
            for group in (
                'nominal',
                'controlled',
                'random_heading'
            ):

                rs = [
                    r for r in results
                    if r['approach'] == a
                    and (
                        r['condition'] == group
                        or group == 'controlled'
                        and r['condition'] not in (
                            'nominal',
                            'random_heading'
                        )
                    )
                ]

                if not rs:
                    continue

                #calculate the success proportion and its confidence interval
                ok = [r for r in rs if r['success']]

                low, high = wilson_interval(
                    len(ok),
                    len(rs)
                )

                #calculate time and path statistics using successful trials only
                tm, sd = mean_std([
                    r['elapsed'] for r in ok
                ])

                pm, ps = mean_std([
                    r['path'] for r in ok
                ])

                summary.append(dict(
                    approach=a,
                    group=group,
                    trials=len(rs),
                    success=len(ok),

                    clean_success=sum(
                        r['clean_success'] for r in rs
                    ),

                    wrong_turns=sum(
                        r['wrong_turn'] for r in rs
                    ),

                    wrong_goals=sum(
                        r['reason'] == 'wrong_goal'
                        for r in rs
                    ),

                    timeouts=sum(
                        r['reason'] == 'timeout'
                        for r in rs
                    ),

                    ci_low=low,
                    ci_high=high,

                    time_mean=tm,
                    time_std=sd,

                    path_mean=pm,
                    path_std=ps,

                    contact_trials=sum(
                        r['contact_seconds'] > 0
                        for r in rs
                    ),

                    contact_events=sum(
                        r['contact_events'] for r in rs
                    ),

                    contact_seconds=sum(
                        r['contact_seconds'] for r in rs
                    ),

                    mean_update_us=float(
                        np.mean([
                            r['mean_update_us'] for r in rs
                        ])
                    )
                ))

        save_csv(
            self.output / 'task4_summary.csv',
            summary
        )

        #mark the evaluation as completed only after saving all results
        atomic_json(
            self.output / 'completed.json',
            dict(trials=len(results))
        )

        self.sup.simulationQuit(0)


if __name__ == '__main__':
    evaluator = Evaluator()

    try:
        evaluator.evaluate()

    except Exception:
        evaluator.sup.simulationQuit(1)
        raise
