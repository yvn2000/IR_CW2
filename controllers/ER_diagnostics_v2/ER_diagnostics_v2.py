
from controller import Supervisor
from pathlib import Path
import csv
import json
import math
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'BBRbotics'))

from BBRController import BBRController


START = [0.007, 0, 0.35]

ROTATION = [
    -0.5773502691896258,
    0.5773502691896258,
    0.5773502691896258,
    2.09
]

MARKER = {
    'A': [0.01, -0.1, 0.193],
    'B': [0.01, -0.0249, 0.193]
}


def rotated_pose(degrees):
    """calculates the robot orientation after applying a heading offset"""

    #compose a world y-axis rotation with the original robot orientation
    axis = [-.5, .5, .5]

    squared_values = []

    for v in axis:
        squared_values.append(v * v)

    norm = math.sqrt(sum(squared_values))

    #convert the original axis-angle rotation into a quaternion
    q = [math.cos(2.09 / 2)]

    for v in axis:
        q.append(v / norm * math.sin(2.09 / 2))

    a = math.radians(degrees) / 2

    c = math.cos(a)
    t = math.sin(a)

    w, x, y, z = q

    #combine the heading rotation with the original orientation
    w, x, y, z = (
        c * w - t * y,
        c * x + t * z,
        c * y + t * w,
        c * z - t * x
    )

    #convert the resulting quaternion back into axis-angle representation
    n = math.sqrt(x * x + y * y + z * z)

    return [
        x / n,
        y / n,
        z / n,
        2 * math.atan2(n, w)
    ]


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


TESTS = [
    ('D6', 'A', 'stationary', 5, 0),
    ('D7', 'A', 'forward', 25, 0),
    ('D8', 'A', 'forward', 5, 20),
    ('D9', 'A', 'bbr', 60, 0),
    ('D10', 'B', 'bbr', 60, 0),
    ('D11', 'A', 'bbr', 60, 0)
]


def branch(x, z):
    """identifies whether the robot has entered either branch of the maze"""

    if -.212401 <= z <= -.107401:
        if x <= -.12:
            return 'left'

        if x >= .12:
            return 'right'

    return ''


def goal(x, z):
    """identifies whether the robot has reached either goal region"""

    b = branch(x, z)

    if abs(x) >= .36:
        return b

    return ''


def compare_contacts(node, walls):
    """compares geometric and physical wall contact detection methods"""

    start = time.perf_counter_ns()
    raw = [[*map(float,p.point),int(p.node_id)] for p in node.getContactPoints(True)]
    shared_ns = time.perf_counter_ns()-start

    start = time.perf_counter_ns()
    hits = sum(y > .003 and any(a-.003 <= x <= b+.003 and c-.003 <= z <= d+.003
               for a,b,c,d in WALLS.values()) for x,y,z,_ in raw)
    a_ns = time.perf_counter_ns()-start

    start = time.perf_counter_ns()
    matches = []
    wall_raw = {}

    for label,wall in walls.items():
        pts = [list(map(float,p.point)) for p in wall.getContactPoints(False)]

        if pts:
            wall_raw[label] = pts

        if any(math.dist(p[:3],q) <= 1e-6 for p in raw for q in pts):
            matches.append(label)

    b_ns = time.perf_counter_ns()-start

    return raw,hits,matches,wall_raw,shared_ns,a_ns,b_ns

def main():
    """runs diagnostic trials comparing both contact detection methods"""

    robot = Supervisor()

    dt = int(robot.getBasicTimeStep())

    if dt != 32:
        raise RuntimeError(f'expected 32 ms, received {dt}')

    step_s = dt / 1000

    node = robot.getSelf()
    marker = robot.getFromDef('Mark')

    if marker is None or node.getField('translation') is None:
        raise RuntimeError(
            'run on the supervisor-enabled e-puck with DEF Mark present'
        )

    walls = find_walls(robot)

    trans = node.getField('translation')
    rot = node.getField('rotation')
    mark = marker.getField('translation')

    motors = []
    ps = []
    gs = []

    for s in ('left', 'right'):
        motors.append(robot.getDevice(f'{s} wheel motor'))

    for i in range(8):
        ps.append(robot.getDevice(f'ps{i}'))

    for i in range(3):
        gs.append(robot.getDevice(f'gs{i}'))

    for m in motors:
        m.setPosition(float('inf'))
        m.setVelocity(0.)

    for s in ps + gs:
        s.enable(dt)

    out = (
        Path(__file__).resolve().parent
        / ('RESULTS_' + time.strftime('%Y%m%d_%H%M%S'))
    )

    out.mkdir(exist_ok=False)

    print(
        'original pose:',
        trans.getSFVec3f(),
        rot.getSFRotation(),
        flush=True
    )

    print('results:', out, flush=True)

    summaries = []

    mode = 'fast'

    robot.simulationSetMode(robot.SIMULATION_MODE_FAST)

    for test, maze, behavior, limit, heading in TESTS:
        robot.simulationSetMode(robot.SIMULATION_MODE_FAST)

        #restore the initial experimental conditions before each trial
        for m in motors:
            m.setVelocity(0.)

        mark.setSFVec3f(MARKER[maze])
        trans.setSFVec3f(START)

        if heading:
            rot.setSFRotation(rotated_pose(heading))
        else:
            rot.setSFRotation(ROTATION)

        node.resetPhysics()

        bbr = BBRController(ground_threshold=.5)

        #allow the robot and sensors to settle before collecting data
        for _ in range(32):
            if robot.step(dt) == -1:
                return

        previous = node.getPosition()

        #initialize movement measurements
        path = 0.
        angle = 0.

        #initialize method a contact measurements
        duration = 0.
        longest = 0.
        streak = 0.

        events = 0
        max_points = 0
        touching = False

        #initialize navigation measurements
        first = ''
        wrong = False

        if test == 'D11' or maze == 'B':
            target = 'right'
        else:
            target = 'left'

        #store both clear, method b only, method a only and both contact counts
        counts = [0, 0, 0, 0]

        #initialize accumulated contact detection computation times
        shared_total = 0
        a_total = 0
        b_total = 0

        #initialize method b contact measurements
        b_events = 0
        b_steps = 0
        b_streak = 0
        b_longest = 0
        b_touching = False

        all_walls = set()
        min_clearance = float('inf')

        #track separate wrong branch entries and their total duration
        wrong_entries = 0
        wrong_steps = 0
        was_wrong = False

        reason = 'timeout'
        min_ground = float('inf')

        start_wall = time.perf_counter()

        fields = [
            'step',
            'time',
            'x',
            'y',
            'z',
            'yaw_delta',
            'path',
            'left',
            'right',
            'branch',
            'goal',
            'wall_points',
            'raw_contacts',
            'ground_mean',
            'matched_walls',
            'wall_raw',
            'shared_ns',
            'a_ns',
            'b_ns',
            'clearance_m',
            'nearest_wall'
        ]

        for i in range(8):
            fields.append(f'ps{i}')

        for i in range(3):
            fields.append(f'gs{i}')

        with (out / f'{test}_{mode}.csv').open(
            'w',
            newline=''
        ) as f:

            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for k in range(1, math.ceil(limit / step_s) + 1):

                #read the sensors before calculating the motor commands
                p = []
                g = []

                for s in ps:
                    p.append(s.getValue())

                for s in gs:
                    g.append(s.getValue())

                if behavior == 'bbr':
                    left, right, _ = bbr.step(p, g)
                else:
                    left, right = {
                        'stationary': (0., 0.),
                        'forward': (3.14, 3.14),
                        'spin': (-3.14, 3.14)
                    }[behavior]

                for m, v in zip(motors, (left, right)):
                    m.setVelocity(v)

                if robot.step(dt) == -1:
                    return

                #reject trials where the simulation mode changes unexpectedly
                if robot.simulationGetMode() != robot.SIMULATION_MODE_FAST:
                    raise RuntimeError(
                        'simulation mode changed during trial'
                    )

                #measure movement resulting from the applied motor commands
                x, y, z = node.getPosition()

                path += math.hypot(
                    x - previous[0],
                    z - previous[2]
                )

                previous = (x, y, z)

                yaw_delta = node.getVelocity()[4] * step_s
                angle += abs(yaw_delta)

                (
                    raw,
                    hits,
                    matches,
                    wall_raw,
                    shared_ns,
                    a_ns,
                    b_ns
                ) = compare_contacts(node, walls)

                #classify whether the two contact detection methods agree
                contact_index = (
                    2 * int(bool(hits))
                    + int(bool(matches))
                )

                counts[contact_index] += 1

                shared_total += shared_ns
                a_total += a_ns
                b_total += b_ns

                #count method b contact events and consecutive contact steps
                b_events += int(bool(matches) and not b_touching)

                b_touching = bool(matches)
                b_steps += int(b_touching)

                if b_touching:
                    b_streak = b_streak + 1
                else:
                    b_streak = 0

                b_longest = max(b_longest, b_streak)

                all_walls.update(matches)

                #record the minimum geometric clearance throughout the trial
                nearest, clear = clearance(x, z)

                min_clearance = min(min_clearance, clear)
                max_points = max(max_points, hits)

                #count method a contact events and contact duration
                if hits:
                    events += int(not touching)

                    duration += step_s
                    streak += step_s

                    longest = max(longest, streak)
                else:
                    streak = 0.

                touching = bool(hits)

                b = branch(x, z)
                h = goal(x, z)

                if b and not first:
                    first = b

                #retain evidence of wrong branch entry even after recovery
                is_wrong = bool(b and b != target)

                wrong |= is_wrong

                wrong_entries += int(is_wrong and not was_wrong)
                wrong_steps += int(is_wrong)

                was_wrong = is_wrong

                #read the sensors again to record the state after movement
                p = []
                g = []

                for s in ps:
                    p.append(s.getValue())

                for s in gs:
                    g.append(s.getValue())

                ground = sum(g) / 3

                min_ground = min(min_ground, ground)

                row = dict(
                    step=k,
                    time=k * step_s,
                    x=x,
                    y=y,
                    z=z,
                    yaw_delta=yaw_delta,
                    path=path,
                    left=left,
                    right=right,
                    branch=b,
                    goal=h,
                    wall_points=hits,
                    raw_contacts=json.dumps(raw),
                    ground_mean=ground,
                    matched_walls=';'.join(matches),
                    wall_raw=json.dumps(wall_raw),
                    shared_ns=shared_ns,
                    a_ns=a_ns,
                    b_ns=b_ns,
                    clearance_m=clear,
                    nearest_wall=nearest
                )

                for i, v in enumerate(p):
                    row[f'ps{i}'] = v

                for i, v in enumerate(g):
                    row[f'gs{i}'] = v

                writer.writerow(row)

                #terminate the trial when either goal region is reached
                if h:
                    if h == target:
                        reason = 'success'
                    else:
                        reason = 'wrong_goal'

                    break

        elapsed = time.perf_counter() - start_wall

        for m in motors:
            m.setVelocity(0.)

        #summarize contact agreement, computational cost and navigation performance
        summary = dict(
            expected_branch=target,
            heading_offset_deg=heading,
            actual_mode=robot.simulationGetMode(),
            both_clear=counts[0],
            b_only=counts[1],
            a_only=counts[2],
            both_contact=counts[3],
            agreement_fraction=(counts[0] + counts[3]) / k,
            shared_mean_us=shared_total / k / 1000,
            a_mean_us=a_total / k / 1000,
            b_mean_us=b_total / k / 1000,
            b_events=b_events,
            b_contact_seconds=b_steps * step_s,
            b_longest_contact=b_longest * step_s,
            contacted_walls=';'.join(sorted(all_walls)),
            min_clearance_m=min_clearance,
            wrong_branch_entries=wrong_entries,
            wrong_branch_seconds=wrong_steps * step_s,
            test=test,
            mode=mode,
            maze=maze,
            behavior=behavior,
            reason=reason,
            first_branch=first,
            wrong_turn=wrong,
            sim_seconds=k * step_s,
            real_seconds=elapsed,
            speed_factor=k * step_s / max(elapsed, 1e-9),
            path_m=path,
            rotation_rad=angle,
            contact_events=events,
            contact_seconds=duration,
            longest_contact=longest,
            max_wall_points=max_points,
            min_ground_mean=min_ground,
            final_x=x,
            final_y=y,
            final_z=z
        )

        summaries.append(summary)

        #update the summary file after every completed trial
        with (out / 'summary.csv').open(
            'w',
            newline=''
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(summary)
            )

            writer.writeheader()
            writer.writerows(summaries)

        print(json.dumps(summary), flush=True)

    print('diagnostics complete:', out, flush=True)

    robot.simulationSetMode(robot.SIMULATION_MODE_PAUSE)


if __name__ == '__main__':
    main()
