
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
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


#pilot checks baseline and shortest window in both mazes
pilot_mode = False

if pilot_mode:
    windows = [10, 3]
    repetitions = 1
else:
    windows = [3, 4, 5, 6, 8, 10, 15]
    repetitions = 3

weight = -.375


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
    """calculates the distance between the robot and the nearest wall"""

    distances = {}

    for n, (a, b, c, d) in WALLS.items():
        distances[n] = math.hypot(
            max(a - x, 0, x - b),
            max(c - z, 0, z - d)
        ) - .037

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
    """identifies wall contacts using contact coordinates and node ids"""

    #match physical contact coordinates reported on both solids
    points = []

    for p in node.getContactPoints(True):
        points.append((tuple(p.getPoint()), p.getNodeId()))

    matches = set()
    ids = set()

    for label, wall in walls.items():
        wall_points = []

        for p in wall.getContactPoints(False):
            wall_points.append(tuple(p.getPoint()))

        #stop searching once a matching contact coordinate is found
        matched = False

        for a, _ in points:
            for b in wall_points:
                if math.dist(a, b) <= 1e-6:
                    matched = True
                    break

            if matched:
                break

        if matched:
            matches.add(label)

        for _, i in points:
            if i == wall.getId():
                ids.add(label)
                break

    return dict(
        contact_point_count=len(points),
        contact_points_json=json.dumps(points),
        wall_contact=int(bool(matches)),
        contacted_walls=';'.join(sorted(matches)),
        wall_id_matches=';'.join(sorted(ids))
    )


def contact_metrics(rows, prefix=''):
    """summarizes contact duration, episodes and contacted walls"""

    flags = []

    for r in rows:
        flags.append(r['wall_contact'])

    #count a new episode only when contact begins
    episodes = 0

    for i, v in enumerate(flags):
        if v and (i == 0 or not flags[i - 1]):
            episodes += 1

    contacted_walls = set()

    for r in rows:
        for w in r['contacted_walls'].split(';'):
            if w:
                contacted_walls.add(w)

    return {
        prefix + 'wall_contact_samples': sum(flags),
        prefix + 'wall_contact_duration_s': sum(flags) * .032,
        prefix + 'wall_contact_episodes': episodes,
        prefix + 'contacted_walls': ';'.join(sorted(contacted_walls))
    }


def wrap(a):
    return (a + 180) % 360 - 180


def main():
    """evaluates different motor decoder window sizes in both mazes"""

    robot = Supervisor()

    dt = int(robot.getBasicTimeStep())

    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')

    node = robot.getFromDef('Controller')
    marker = robot.getFromDef('Mark')

    if node is None or marker is None:
        raise RuntimeError('missing robot or marker def')

    walls = find_walls(robot)

    wall_ids = {}

    for n, w in walls.items():
        wall_ids[n] = w.getId()

    print('Wall nodes:', wall_ids, flush=True)

    pos = node.getField('translation')
    rot = node.getField('rotation')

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
        for m in motors:
            m.setVelocity(0.)

    def advance():
        if robot.step(dt) == -1:
            raise SystemExit

    folder = (
        Path(__file__).resolve().parent
        / 'LOGS_DECODER'
        / f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    )

    folder.mkdir(parents=True)

    print('Decoder refinement logs:', folder, flush=True)

    try:
        with (
            (folder / 'decoder_samples.csv').open('w', newline='') as f,
            (folder / 'decoder_summary.csv').open('w', newline='') as g
        ):
            writer = None
            summary = None

            trial = 0

            for window in windows:
                for present in (0, 1):
                    for rep in range(repetitions):
                        trial += 1

                        stop()

                        #restore the marker and robot to their initial positions
                        if present:
                            marker_y = -.0249
                        else:
                            marker_y = -.1

                        marker.getField('translation').setSFVec3f([
                            .01, marker_y, .193
                        ])

                        pos.setSFVec3f([.007, 0., .35])
                        rot.setSFRotation([-.5, .5, .5, 2.09])

                        node.resetPhysics()

                        #identical stationary settling before every trial
                        for _ in range(32):
                            advance()

                        snn = NeuroboticsSNN()

                        #replace the default decoder with the window size being tested
                        snn.decoder = BidirectionalMotorDecoder(
                            window_steps=window,
                            dt=snn.dt,
                            reference_frequency=31.25,
                            max_velocity=6.28
                        )

                        snn.decoder.reset()

                        original = snn.W.copy()

                        for source, dest in [
                            ('AVOID_L', 'LF'),
                            ('AVOID_R', 'RF')
                        ]:
                            snn.W[
                                snn.index[dest],
                                snn.index[source]
                            ] = weight

                        #verify that only the intended connections were modified
                        expected = original.copy()

                        for source, dest in [
                            ('AVOID_L', 'LF'),
                            ('AVOID_R', 'RF')
                        ]:
                            expected[
                                snn.index[dest],
                                snn.index[source]
                            ] = weight

                        assert np.array_equal(snn.W, expected)

                        matrix = node.getOrientation()

                        #identify the local robot axis aligned with the corridor
                        axis = max(
                            range(3),
                            key=lambda i: abs(matrix[6 + i])
                        )

                        if matrix[6 + axis] > 0:
                            sign = -1
                        else:
                            sign = 1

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

                            length += math.hypot(
                                x - previous[0],
                                z - previous[2]
                            )

                            previous = (x, y, z)

                            wall, c = clearance(x, z)

                            p = []
                            q = []

                            for s in ps:
                                p.append(s.getValue())

                            for s in gs:
                                q.append(s.getValue())

                            left, right, d = snn.step(p, q)

                            for v in (left, right):
                                if not (
                                    math.isfinite(v)
                                    and abs(v) <= 6.28 + 1e-9
                                ):
                                    raise RuntimeError(
                                        'invalid motor command'
                                    )

                            row = dict(
                                trial=trial,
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

                            for i, v in enumerate(p):
                                row[f'ps{i}_raw'] = v

                            for i, v in enumerate(q):
                                row[f'gs{i}_raw'] = v

                            for group, values in d.items():
                                for name, v in values.items():
                                    row[f'{group}_{name}'] = v

                            if writer is None:
                                writer = csv.DictWriter(
                                    f,
                                    fieldnames=list(row)
                                )

                                writer.writeheader()

                            writer.writerow(row)
                            rows.append(row)

                            #diagnostic termination only, never an input to the snn
                            if (
                                abs(x) >= .36
                                and -.212401 < z < -.107401
                            ):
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
                        branch = []

                        for r in rows:
                            if (
                                .12 <= abs(r['x']) <= .30
                                and -.212401 < r['z'] < -.107401
                            ):
                                branch.append(r)

                        #calculate heading errors relative to the branch direction
                        errors = []

                        for r in branch:
                            if r['x'] > 0:
                                target_heading = -90
                            else:
                                target_heading = 90

                            errors.append(
                                wrap(r['heading_deg'] - target_heading)
                            )

                        turns = []

                        for r in rows:
                            if r['spikes_TURN_L'] or r['spikes_TURN_R']:
                                turns.append(r)

                        clearance_values = []
                        near_wall_samples = 0

                        turn_l_values = []
                        turn_r_values = []

                        avoid_l_values = []
                        avoid_r_values = []

                        for r in rows:
                            clearance_values.append(r['clearance_m'])

                            if r['clearance_m'] <= .001:
                                near_wall_samples += 1

                            turn_l_values.append(r['spikes_TURN_L'])
                            turn_r_values.append(r['spikes_TURN_R'])

                            avoid_l_values.append(r['spikes_AVOID_L'])
                            avoid_r_values.append(r['spikes_AVOID_R'])

                        min_clearance_m = min(clearance_values)

                        turn_l = sum(turn_l_values)
                        turn_r = sum(turn_r_values)

                        avoid_l = sum(avoid_l_values)
                        avoid_r = sum(avoid_r_values)

                        if errors:
                            branch_heading_range_deg = (
                                max(errors) - min(errors)
                            )

                            squared_errors = []

                            for e in errors:
                                squared_errors.append(e * e)

                            branch_heading_rms_deg = math.sqrt(
                                sum(squared_errors) / len(errors)
                            )
                        else:
                            branch_heading_range_deg = ''
                            branch_heading_rms_deg = ''

                        branch_clearances = []

                        for r in branch:
                            branch_clearances.append(r['clearance_m'])

                        branch_min_clearance_m = min(
                            branch_clearances,
                            default=''
                        )

                        if turns:
                            #check whether all memory neurons fired at turn initiation
                            memory_active_at_turn = True

                            for n in ('M1', 'M2', 'M3'):
                                if not turns[0]['spikes_' + n]:
                                    memory_active_at_turn = False
                                    break

                            memory_active_at_turn = int(
                                memory_active_at_turn
                            )

                            #allow the decoder window to clear after the final turn spike
                            turn_end_index = min(
                                turns[-1]['step'] + window + 1,
                                len(rows) - 1
                            )

                            turn_relative_deg = wrap(
                                rows[turn_end_index]['heading_deg']
                                - turns[0]['heading_deg']
                            )
                        else:
                            memory_active_at_turn = ''
                            turn_relative_deg = ''

                        result = dict(
                            trial=trial,
                            window_steps=window,
                            weight=weight,
                            marker=present,
                            repetition=rep,
                            outcome=outcome,
                            duration_s=rows[-1]['time'],
                            path_length_m=length,
                            min_clearance_m=min_clearance_m,
                            near_wall_samples=near_wall_samples,
                            branch_samples=len(branch),
                            branch_heading_range_deg=branch_heading_range_deg,
                            branch_heading_rms_deg=branch_heading_rms_deg,
                            branch_min_clearance_m=branch_min_clearance_m,
                            turn_l=turn_l,
                            turn_r=turn_r,
                            memory_active_at_turn=memory_active_at_turn,
                            turn_relative_deg=turn_relative_deg,
                            avoid_l=avoid_l,
                            avoid_r=avoid_r
                        )

                        result['turn_measurement_delay_s'] = (
                            (window + 1) * .032
                        )

                        #check whether enough samples exist to measure the complete turn
                        if turns:
                            if turns[-1]['step'] + window + 1 < len(rows):
                                result['turn_measurement_complete'] = 1
                            else:
                                result['turn_measurement_complete'] = 0
                        else:
                            result['turn_measurement_complete'] = 0

                        #measure heading after a fixed 512 ms delay for fair comparison
                        if turns and turns[-1]['step'] + 16 < len(rows):
                            fixed_turn_end_index = turns[-1]['step'] + 16

                            result['turn_relative_fixed_512ms_deg'] = wrap(
                                rows[fixed_turn_end_index]['heading_deg']
                                - turns[0]['heading_deg']
                            )
                        else:
                            result['turn_relative_fixed_512ms_deg'] = ''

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
