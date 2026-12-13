
from controller import Supervisor
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import sys
import csv
import math
import json
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'neurobotics'))

from NeuroboticsSNN import NeuroboticsSNN
from LIF_neuron import LIFNeuron


#pilot checks baseline and both extreme time constants in both mazes
pilot_mode = False

time_constants = (
    [.1, .05, .15]
    if pilot_mode
    else [.1, .05, .075, .125, .15]
)

window = 6
weight = -.375
repetitions = 1 if pilot_mode else 3

MEMORY = ('M1', 'M2', 'M3')


def make_network(memory_tau):
    """creates a network with the specified memory neuron time constant"""

    #use the finalized network without overriding its connections or decoder
    snn = NeuroboticsSNN()

    for source, dest in [('AVOID_L', 'LF'), ('AVOID_R', 'RF')]:
        if snn.W[snn.index[dest], snn.index[source]] != weight:
            raise RuntimeError('expected finalized avoidance weight of -.375')

    #replace only the three memory neurons with otherwise identical lif neurons
    for name in MEMORY:
        snn.neurons[snn.index[name]] = LIFNeuron(
            tau=memory_tau,
            resistance=1.,
            threshold=1.,
            reset_potential=0.
        )

    snn.reset()

    return snn


def memory_metrics(rows):
    """measures memory activation, retention and direction selection"""

    #use the first junction spike as the decision reference, not the eventual branch
    junction = next(
        (r for r in rows if r['spikes_JUNCTION']),
        None
    )

    marker = next(
        (r for r in rows if r['spikes_MARKER']),
        None
    )

    first = next(
        (r for r in rows if any(r['spikes_' + n] for n in MEMORY)),
        None
    )

    #the marker exit is a spatial observation proxy, never a controller input
    exit_row = next(
        (r for r in rows if r['z'] <= .153),
        None
    )

    #measure memory retention between leaving the marker and reaching the junction
    retained = [
        r for r in rows
        if exit_row is not None
        and junction is not None
        and exit_row['step'] <= r['step'] < junction['step']
    ]

    #measure memory activity during the ten samples immediately before the junction
    recent = [
        r for r in rows
        if junction is not None
        and junction['step'] - 10 <= r['step'] < junction['step']
    ]

    selected = next(
        (
            r for r in rows
            if r['spikes_SELECT_L'] or r['spikes_SELECT_R']
        ),
        None
    )

    if selected is None:
        decision = 'none'
    elif selected['spikes_SELECT_L'] and selected['spikes_SELECT_R']:
        decision = 'both'
    elif selected['spikes_SELECT_L']:
        decision = 'left'
    else:
        decision = 'right'

    expected = 'right' if rows[0]['marker'] else 'left'

    result = dict(
        first_marker_s=marker['time'] if marker else '',
        first_memory_s=first['time'] if first else '',
        first_marker_to_memory_s=(
            first['time'] - marker['time']
            if first and marker else ''
        ),
        marker_exit_proxy_s=exit_row['time'] if exit_row else '',
        first_junction_s=junction['time'] if junction else '',
        retention_samples=len(retained),
        pre_junction_samples=len(recent),
        first_selection=decision,
        correct_first_selection=int(decision == expected),
        marker_spikes=sum(r['spikes_MARKER'] for r in rows),
        select_l=sum(r['spikes_SELECT_L'] for r in rows),
        select_r=sum(r['spikes_SELECT_R'] for r in rows),
        false_memory_activation=int(
            not rows[0]['marker'] and first is not None
        )
    )

    #calculate total spike counts and firing rates for each memory neuron
    for n in MEMORY:
        result[n + '_spikes'] = sum(
            r['spikes_' + n] for r in rows
        )

        result[n + '_retention_hz'] = (
            sum(r['spikes_' + n] for r in retained)
            / (.032 * len(retained))
            if retained else ''
        )

        result[n + '_pre_junction_hz'] = (
            sum(r['spikes_' + n] for r in recent)
            / (.032 * len(recent))
            if recent else ''
        )

    return result


WALLS = {
    'front': (-.452842, .447158, -.272401, -.212401),
    'left_end': (-.447842, -.417842, -.452401, .447599),
    'right_end': (.422158, .452158, -.452401, .447599),
    'back': (-.452842, .447158, .422599, .452599),
    'stem_left': (-.095, -.045, -.077, .423),
    'stem_right': (.062, .112, -.069, .431),
    'branch_left': (-.444, -.044, -.107401, -.057401),
    'branch_right': (.061, .461, -.107401, -.057401),
    'outer_front': (-.452842, .447158, -.447401, -.417401),
}


def clearance(x, z):
    """calculates the robot clearance from the nearest wall"""

    distances = {
        n: math.hypot(
            max(a - x, 0, x - b),
            max(c - z, 0, z - d)
        ) - .037
        for n, (a, b, c, d) in WALLS.items()
    }

    n = min(distances, key=distances.get)

    return n, distances[n]


#identify the supplied walls by unique solid names rather than repeated def names
WALL_NAMES = dict(zip(WALLS, [
    'red box(8)',
    'red box(2)',
    'red box(3)',
    'red box(1)',
    'red box(5)',
    'red box(4)',
    'red box(6)',
    'red box(7)',
    'red box'
]))


def find_walls(robot):
    """locates the wall nodes required for physical contact detection"""

    children = robot.getRoot().getField('children')

    found = {}

    for i in range(children.getCount()):
        child = children.getMFNode(i)
        field = child.getField('name')

        if field is not None:
            name = field.getSFString()

            for label, expected in WALL_NAMES.items():
                if name == expected:
                    found[label] = child

    if set(found) != set(WALL_NAMES):
        raise RuntimeError(
            f'missing walls: {set(WALL_NAMES) - set(found)}'
        )

    return found


def contacts(node, walls):
    """identifies physical contacts between the robot and maze walls"""

    #match physical contact coordinates reported on both solids
    points = [
        (tuple(p.getPoint()), p.getNodeId())
        for p in node.getContactPoints(True)
    ]

    matches = set()
    ids = set()

    for label, wall in walls.items():
        wall_points = [
            tuple(p.getPoint())
            for p in wall.getContactPoints(False)
        ]

        if any(
            math.dist(a, b) <= 1e-6
            for a, _ in points
            for b in wall_points
        ):
            matches.add(label)

        #retain node id matches separately for diagnostic comparison
        if any(i == wall.getId() for _, i in points):
            ids.add(label)

    return dict(
        contact_point_count=len(points),
        contact_points_json=json.dumps(points),
        wall_contact=int(bool(matches)),
        contacted_walls=';'.join(sorted(matches)),
        wall_id_matches=';'.join(sorted(ids))
    )


def contact_metrics(rows, prefix=''):
    """summarizes contact duration, episodes and contacted walls"""

    flags = [r['wall_contact'] for r in rows]

    return {
        prefix + 'wall_contact_samples': sum(flags),

        prefix + 'wall_contact_duration_s': sum(flags) * .032,

        #count the beginning of each separate contact episode
        prefix + 'wall_contact_episodes': sum(
            v and (i == 0 or not flags[i - 1])
            for i, v in enumerate(flags)
        ),

        prefix + 'contacted_walls': ';'.join(sorted({
            w
            for r in rows
            for w in r['contacted_walls'].split(';')
            if w
        }))
    }


def wrap(a):
    """wraps an angle into the interval from -180 to 180 degrees"""

    return (a + 180) % 360 - 180


def main():
    """evaluates navigation and memory sensitivity across different time constants"""

    robot = Supervisor()

    dt = int(robot.getBasicTimeStep())

    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')

    node = robot.getFromDef('Controller')
    marker = robot.getFromDef('Mark')

    if node is None or marker is None:
        raise RuntimeError('missing robot or marker def')

    walls = find_walls(robot)

    print(
        'Wall nodes:',
        {n: w.getId() for n, w in walls.items()},
        flush=True
    )

    pos = node.getField('translation')
    rot = node.getField('rotation')

    #retrieve and configure the wheel motors
    motors = []

    for n in ('left wheel motor', 'right wheel motor'):
        motors.append(robot.getDevice(n))

    for m in motors:
        m.setPosition(float('inf'))
        m.setVelocity(0.)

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

    #create a unique results directory for each experimental run
    folder = (
        Path(__file__).resolve().parents[2]
        / 'neurobotics'
        / 'TASK_3C'
        / 'Experiment_02_TimeConstant'
        / 'RESULTS'
        / f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    )

    folder.mkdir(parents=True)

    #record the experimental configuration for reproducibility
    (folder / 'configuration.json').write_text(
        json.dumps(
            dict(
                pilot_mode=pilot_mode,
                time_constants=time_constants,
                repetitions=repetitions,
                memory_threshold=1.,
                window_steps=window,
                avoidance_weight=weight,
                timestep_s=.032,
                trial_limit_s=30,
                start_translation=[.007, 0., .35],
                start_rotation=[-.5, .5, .5, 2.09]
            ),
            indent=2
        )
    )

    print('Time constant experiment logs:', folder, flush=True)

    try:
        with (folder / 'time_constant_samples.csv').open('w', newline='') as f, \
                (folder / 'time_constant_summary.csv').open('w', newline='') as g:

            writer = None
            summary = None

            trial = 0

            #evaluate each time constant in both mazes with the configured repetitions
            for memory_tau in time_constants:
                for present in (0, 1):
                    for rep in range(repetitions):

                        trial += 1

                        stop()

                        #restore the initial robot pose and marker configuration
                        marker.getField('translation').setSFVec3f([
                            .01,
                            -.0249 if present else -.1,
                            .193
                        ])

                        pos.setSFVec3f([.007, 0., .35])
                        rot.setSFRotation([-.5, .5, .5, 2.09])

                        node.resetPhysics()

                        #identical stationary settling before every trial
                        for _ in range(32):
                            advance()

                        snn = make_network(memory_tau)

                        #identify the local robot axis used to measure heading
                        matrix = node.getOrientation()

                        axis = max(
                            range(3),
                            key=lambda i: abs(matrix[6 + i])
                        )

                        sign = -1 if matrix[6 + axis] > 0 else 1

                        previous = node.getPosition()

                        length = 0.
                        rows = []

                        outcome = 'timeout'

                        for k in range(math.floor(30 / .032)):
                            advance()

                            x, y, z = node.getPosition()
                            matrix = node.getOrientation()

                            heading = math.degrees(
                                math.atan2(
                                    -sign * matrix[axis],
                                    -sign * matrix[6 + axis]
                                )
                            )

                            #accumulate the distance travelled in the horizontal plane
                            length += math.hypot(
                                x - previous[0],
                                z - previous[2]
                            )

                            previous = (x, y, z)

                            wall, c = clearance(x, z)

                            #read the sensors and advance the neural network
                            p = [s.getValue() for s in ps]
                            q = [s.getValue() for s in gs]

                            left, right, d = snn.step(p, q)

                            if not all(
                                math.isfinite(v) and abs(v) <= 6.28 + 1e-9
                                for v in (left, right)
                            ):
                                raise RuntimeError('invalid motor command')

                            #record navigation measurements and experimental parameters
                            row = dict(
                                trial=trial,
                                threshold=1.,
                                memory_tau=memory_tau,
                                window_steps=window,
                                weight=weight,
                                marker=present,
                                repetition=rep,
                                step=k,
                                time=(k + 1) * .032,
                                simulation_time_s=robot.getTime(),
                                x=x,
                                y=y,
                                z=z,
                                heading_deg=heading,
                                angular_velocity_y=node.getVelocity()[4],
                                path_length_m=length,
                                nearest_wall=wall,
                                clearance_m=c,
                                left_command=left,
                                right_command=right
                            )

                            row.update(contacts(node, walls))

                            row.update({
                                f'ps{i}_raw': v
                                for i, v in enumerate(p)
                            })

                            row.update({
                                f'gs{i}_raw': v
                                for i, v in enumerate(q)
                            })

                            #include all neural diagnostic values in the sample
                            for group, values in d.items():
                                row.update({
                                    f'{group}_{name}': v
                                    for name, v in values.items()
                                })

                            #initialize the csv header using the first recorded sample
                            if writer is None:
                                writer = csv.DictWriter(
                                    f,
                                    fieldnames=list(row)
                                )

                                writer.writeheader()

                            writer.writerow(row)
                            rows.append(row)

                            #diagnostic termination only, never an input to the snn
                            if abs(x) >= .36 and -.212401 < z < -.107401:
                                if (x > 0) == bool(present):
                                    outcome = 'correct_branch'
                                else:
                                    outcome = 'wrong_branch'

                                break

                            motors[0].setVelocity(left)
                            motors[1].setVelocity(right)

                        stop()
                        f.flush()

                        #fixed spatial interval excludes junction and end wall approaches
                        branch = [
                            r for r in rows
                            if .12 <= abs(r['x']) <= .30
                            and -.212401 < r['z'] < -.107401
                        ]

                        #measure heading deviations relative to the ideal branch direction
                        errors = [
                            wrap(
                                r['heading_deg']
                                - (-90 if r['x'] > 0 else 90)
                            )
                            for r in branch
                        ]

                        turns = [
                            r for r in rows
                            if r['spikes_TURN_L'] or r['spikes_TURN_R']
                        ]

                        #summarize navigation accuracy, clearance and turning behaviour
                        result = dict(
                            trial=trial,
                            threshold=1.,
                            memory_tau=memory_tau,
                            window_steps=window,
                            weight=weight,
                            marker=present,
                            repetition=rep,
                            outcome=outcome,
                            duration_s=rows[-1]['time'],
                            path_length_m=length,

                            min_clearance_m=min(
                                r['clearance_m'] for r in rows
                            ),

                            near_wall_samples=sum(
                                r['clearance_m'] <= .001
                                for r in rows
                            ),

                            branch_samples=len(branch),

                            branch_heading_range_deg=(
                                max(errors) - min(errors)
                                if errors else ''
                            ),

                            branch_heading_rms_deg=(
                                math.sqrt(
                                    sum(e * e for e in errors)
                                    / len(errors)
                                )
                                if errors else ''
                            ),

                            branch_min_clearance_m=min(
                                (r['clearance_m'] for r in branch),
                                default=''
                            ),

                            turn_l=sum(
                                r['spikes_TURN_L'] for r in rows
                            ),

                            turn_r=sum(
                                r['spikes_TURN_R'] for r in rows
                            ),

                            memory_active_at_turn=(
                                int(all(
                                    turns[0]['spikes_' + n]
                                    for n in ('M1', 'M2', 'M3')
                                ))
                                if turns else ''
                            ),

                            turn_relative_deg=(
                                wrap(
                                    rows[
                                        min(
                                            turns[-1]['step'] + window + 1,
                                            len(rows) - 1
                                        )
                                    ]['heading_deg']
                                    - turns[0]['heading_deg']
                                )
                                if turns else ''
                            ),

                            avoid_l=sum(
                                r['spikes_AVOID_L'] for r in rows
                            ),

                            avoid_r=sum(
                                r['spikes_AVOID_R'] for r in rows
                            )
                        )

                        #allow the decoder window to account for residual turning activity
                        result['turn_measurement_delay_s'] = (
                            (window + 1) * .032
                        )

                        result['turn_measurement_complete'] = int(
                            bool(turns)
                            and turns[-1]['step'] + window + 1 < len(rows)
                        )

                        #also measure turning using a fixed delay of sixteen timesteps
                        result['turn_relative_fixed_512ms_deg'] = (
                            wrap(
                                rows[turns[-1]['step'] + 16]['heading_deg']
                                - turns[0]['heading_deg']
                            )
                            if turns
                            and turns[-1]['step'] + 16 < len(rows)
                            else ''
                        )

                        #include memory and contact measurements in the trial summary
                        result.update(memory_metrics(rows))
                        result.update(contact_metrics(rows))
                        result.update(contact_metrics(branch, 'branch_'))

                        if summary is None:
                            summary = csv.DictWriter(
                                g,
                                fieldnames=list(result)
                            )

                            summary.writeheader()

                        summary.writerow(result)
                        g.flush()

                        print(result, flush=True)

        print(f'Completed {trial} trials', flush=True)

    finally:
        stop()

    #remain stationary after the experiment
    while robot.step(dt) != -1:
        pass


if __name__ == '__main__':
    main()
