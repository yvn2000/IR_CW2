
from controller import Supervisor
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import csv
import json
import math
import sys


root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'neurobotics'))

from NeuroboticsSNN import NeuroboticsSNN
from LIF_neuron import LIFNeuron


DT = .032
MEMORY = ('M1', 'M2', 'M3')
REPETITIONS = 1


def write_csv(path, rows):
    """writes recorded samples using the keys of the first row as column names"""

    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))

        writer.writeheader()
        writer.writerows(rows)


def update(snn, p, g):
    """advances the neural network and collects its diagnostic outputs"""

    #the same neural update is used for recording and replay
    left, right, diagnostics = snn.step(p, g)

    if not all(
        math.isfinite(v) and abs(v) <= 6.28 + 1e-9
        for v in (left, right)
    ):
        raise RuntimeError('invalid motor command')

    row = dict(
        left_command=left,
        right_command=right
    )

    #convert the grouped neural diagnostics into individual csv fields
    for group, values in diagnostics.items():
        row.update({
            f'{group}_{name}': v
            for name, v in values.items()
        })

    return row


def decision(rows):
    """identifies the first direction selection produced by the neural network"""

    for r in rows:
        l = r['spikes_SELECT_L']
        rr = r['spikes_SELECT_R']

        if l or rr:
            if l and rr:
                return 'both'

            if l:
                return 'left'

            return 'right'

    return 'none'


def compare(original, replay):
    """measures differences between recorded and replayed neural activity"""

    #compare every neural and motor output at the corresponding sample
    if len(original) != len(replay):
        raise RuntimeError('replay length mismatch')

    result = {}

    #compare each category of neural diagnostics separately
    for prefix in (
        'normalized_',
        'sensory_spikes_',
        'spikes_',
        'potentials_',
        'currents_',
        'motor_'
    ):
        keys = [
            k for k in original[0]
            if k.startswith(prefix)
        ]

        errors = [
            abs(float(a[k]) - float(b[k]))
            for a, b in zip(original, replay)
            for k in keys
        ]

        result[prefix + 'max_error'] = max(errors)
        result[prefix + 'mismatches'] = sum(
            e > 1e-10 for e in errors
        )

    #measure maximum error and root mean squared error for each wheel
    for k in ('left_command', 'right_command'):
        errors = [
            abs(float(a[k]) - float(b[k]))
            for a, b in zip(original, replay)
        ]

        result[k + '_max_error'] = max(errors)

        result[k + '_rmse'] = math.sqrt(
            sum(e * e for e in errors) / len(errors)
        )

    return result


def main():
    """records closed-loop navigation and performs exact and altered open-loop replay"""

    robot = Supervisor()

    dt = int(robot.getBasicTimeStep())

    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')

    node = robot.getFromDef('Controller')
    marker = robot.getFromDef('Mark')

    if node is None or marker is None:
        raise RuntimeError('missing robot or marker def')

    #retrieve and configure the wheel motors
    motors = []

    for n in ('left wheel motor', 'right wheel motor'):
        motors.append(robot.getDevice(n))

    for m in motors:
        m.setPosition(float('inf'))
        m.setVelocity(0.)

        if m.getMaxVelocity() < 6.28 - 1e-9:
            raise RuntimeError('motor limit too low')

    ps = []
    gs = []

    for i in range(8):
        ps.append(robot.getDevice(f'ps{i}'))

    for i in range(3):
        gs.append(robot.getDevice(f'gs{i}'))

    for s in ps + gs:
        s.enable(dt)

    def stop():
        """sets both wheel velocities to zero"""

        for m in motors:
            m.setVelocity(0.)

    def advance():
        """advances the simulation by one timestep"""

        if robot.step(dt) == -1:
            raise SystemExit

    def reset_world(present):
        """restores the robot pose and configures marker visibility"""

        stop()

        marker.getField('translation').setSFVec3f([
            .01,
            -.0249 if present else -.1,
            .193
        ])

        node.getField('translation').setSFVec3f([
            .007,
            0.,
            .35
        ])

        node.getField('rotation').setSFRotation([
            -.5,
            .5,
            .5,
            2.09
        ])

        node.resetPhysics()

        #allow the robot and sensors to settle before recording or replay
        for _ in range(32):
            advance()

    #create a unique results directory for each experimental run
    folder = (
        root
        / 'neurobotics'
        / 'TASK_3D'
        / 'RESULTS'
        / f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    )

    folder.mkdir(parents=True)

    #record the experimental parameters for reproducibility
    (folder / 'configuration.json').write_text(
        json.dumps(
            dict(
                dt=DT,
                repetitions=REPETITIONS,
                thresholds=[1., 1.2],
                start_translation=[.007, 0, .35],
                start_rotation=[-.5, .5, .5, 2.09],
                settle_steps=32,
                max_steps=937,
                replay_motor_command=0
            ),
            indent=2
        )
    )

    print('Task 3.D logs:', folder, flush=True)

    summaries = []

    try:
        for present in (0, 1):
            for rep in range(REPETITIONS):

                tag = f'maze_{"B" if present else "A"}_rep_{rep + 1}'

                reset_world(present)

                snn = NeuroboticsSNN()

                rows = []
                outcome = 'timeout'

                #record a closed-loop trial using live sensor readings
                for k in range(937):
                    advance()

                    p = [s.getValue() for s in ps]
                    g = [s.getValue() for s in gs]

                    x, y, z = node.getPosition()

                    row = dict(
                        step=k,
                        time=(k + 1) * DT,
                        x=x,
                        y=y,
                        z=z
                    )

                    row.update({
                        f'ps{i}_raw': v
                        for i, v in enumerate(p)
                    })

                    row.update({
                        f'gs{i}_raw': v
                        for i, v in enumerate(g)
                    })

                    row.update(update(snn, p, g))

                    rows.append(row)

                    #position is only used to terminate the diagnostic recording
                    if abs(x) >= .36 and -.212401 < z < -.107401:
                        if (x > 0) == bool(present):
                            outcome = 'correct_branch'
                        else:
                            outcome = 'wrong_branch'

                        break

                    motors[0].setVelocity(row['left_command'])
                    motors[1].setVelocity(row['right_command'])

                stop()

                path = folder / f'{tag}_closed_loop.csv'

                write_csv(path, rows)

                print(
                    tag,
                    'recording:',
                    outcome,
                    len(rows),
                    'samples',
                    decision(rows),
                    flush=True
                )

                #read the saved raw sensor sequence rather than live sensor values
                with path.open(newline='', encoding='utf-8') as f:
                    recorded = list(csv.DictReader(f))

                #only replay recordings that successfully reached the correct branch
                if outcome != 'correct_branch':
                    print(
                        'recording unsuccessful; inspect before replay',
                        flush=True
                    )

                    continue

                #compare the original neural configuration with an altered memory threshold
                for threshold in (1., 1.2):
                    reset_world(present)

                    snn = NeuroboticsSNN()

                    #modify only the memory neurons during the altered replay
                    if threshold != 1.:
                        for name in MEMORY:
                            snn.neurons[snn.index[name]] = LIFNeuron(
                                tau=.1,
                                resistance=1.,
                                threshold=threshold,
                                reset_potential=0.
                            )

                    snn.reset()

                    replay = []

                    for k, r in enumerate(recorded):

                        #motors remain at zero and no live sensor readings enter the snn
                        advance()

                        p = [
                            float(r[f'ps{i}_raw'])
                            for i in range(8)
                        ]

                        g = [
                            float(r[f'gs{i}_raw'])
                            for i in range(3)
                        ]

                        #retain the recorded trajectory for comparison without moving the robot
                        row = dict(
                            step=k,
                            time=(k + 1) * DT,
                            recorded_x=float(r['x']),
                            recorded_y=float(r['y']),
                            recorded_z=float(r['z']),
                            applied_left=0.,
                            applied_right=0.
                        )

                        row.update({
                            f'ps{i}_raw': v
                            for i, v in enumerate(p)
                        })

                        row.update({
                            f'gs{i}_raw': v
                            for i, v in enumerate(g)
                        })

                        row.update(update(snn, p, g))

                        replay.append(row)

                    if threshold == 1.:
                        mode = 'exact'
                    else:
                        mode = 'altered'

                    write_csv(
                        folder / f'{tag}_{mode}_replay.csv',
                        replay
                    )

                    result = dict(
                        maze=tag,
                        mode=mode,
                        threshold=threshold,
                        samples=len(replay),
                        recording_outcome=outcome,
                        original_selection=decision(rows),
                        replay_selection=decision(replay)
                    )

                    #compare total spike counts for neurons involved in memory and turning
                    for name in (
                        'MARKER',
                        *MEMORY,
                        'JUNCTION',
                        'SELECT_L',
                        'SELECT_R',
                        'TURN_L',
                        'TURN_R'
                    ):
                        result['original_' + name] = sum(
                            r['spikes_' + name] for r in rows
                        )

                        result['replay_' + name] = sum(
                            r['spikes_' + name] for r in replay
                        )

                    #compare neural activity and decoded motor commands sample by sample
                    result.update(compare(rows, replay))

                    summaries.append(result)

                    write_csv(
                        folder / 'replay_summary.csv',
                        summaries
                    )

                    print(result, flush=True)

        print(
            'Completed replay comparisons:',
            len(summaries),
            flush=True
        )

    finally:
        stop()

    #keep the robot stationary after the experiment has completed
    while robot.step(dt) != -1:
        pass


if __name__ == '__main__':
    main()
