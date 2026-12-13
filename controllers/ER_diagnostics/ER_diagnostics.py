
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


#wall rectangles from the supplied world in x-z coordinates
WALLS = [
    (-.095, -.045, -.077, .423),
    (.062, .112, -.069, .431),
    (-.444, -.044, -.107401, -.057401),
    (.061, .461, -.107401, -.057401),
    (-.452842, .447158, -.272401, -.212401),
    (-.447842, -.417842, -.452401, .447599),
    (.422158, .452158, -.452401, .447599),
    (-.452842, .447158, .422599, .452599)
]

TESTS = [
    ('D1', 'A', 'stationary', 5),
    ('D2', 'A', 'forward', 25),
    ('D3', 'A', 'spin', 8),
    ('D4', 'A', 'bbr', 60),
    ('D5', 'B', 'bbr', 60)
]

#repeat both navigation tests in fast mode after the real-time reference batch
RUN_REALTIME = True
RUN_FAST = True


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

    if abs(x) >= .33:
        return b

    return ''


def contacts(node):
    """records physical contact points and identifies potential wall contacts"""

    #retain raw points for validation rather than assuming node ids identify the other body
    points = node.getContactPoints(True)

    raw = []
    hits = 0

    for p in points:
        x, y, z = map(float, p.point)

        raw.append([x, y, z, int(p.node_id)])

        #provisional spatial classification excludes floor and marker top contacts
        if y > .003:
            for a, b, c, d in WALLS:
                if (
                    a - .003 <= x <= b + .003
                    and c - .003 <= z <= d + .003
                ):
                    hits += 1

                    #count each contact point only once
                    break

    return raw, hits


def main():
    """runs diagnostic trials to evaluate navigation and contact detection"""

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

    modes = []

    if RUN_REALTIME:
        modes.append(
            ('realtime', robot.SIMULATION_MODE_REAL_TIME, TESTS)
        )

    if RUN_FAST:
        modes.append(
            ('fast', robot.SIMULATION_MODE_FAST, TESTS)
        )

    summaries = []

    for mode, mode_id, tests in modes:
        robot.simulationSetMode(mode_id)

        for test, maze, behavior, limit in tests:

            #restore the initial experimental conditions before each trial
            for m in motors:
                m.setVelocity(0.)

            mark.setSFVec3f(MARKER[maze])
            trans.setSFVec3f(START)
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

            #initialize contact measurements
            duration = 0.
            longest = 0.
            streak = 0.

            events = 0
            max_points = 0
            touching = False

            #initialize navigation measurements
            first = ''
            wrong = False

            if maze == 'A':
                target = 'left'
            else:
                target = 'right'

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
                'ground_mean'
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

                    #measure movement resulting from the applied motor commands
                    x, y, z = node.getPosition()

                    path += math.hypot(
                        x - previous[0],
                        z - previous[2]
                    )

                    previous = (x, y, z)

                    yaw_delta = node.getVelocity()[4] * step_s
                    angle += abs(yaw_delta)

                    raw, hits = contacts(node)

                    max_points = max(max_points, hits)

                    if hits:
                        #count a new contact event only when contact begins
                        events += int(not touching)

                        duration += step_s
                        streak += step_s

                        longest = max(longest, streak)
                    else:
                        streak = 0.

                    touching = bool(hits)

                    b = branch(x, z)
                    h = goal(x, z)

                    #retain the first branch entered during the trial
                    if b and not first:
                        first = b

                    #retain evidence of a wrong turn even if the robot later recovers
                    wrong |= bool(b and b != target)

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
                        ground_mean=ground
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

            #summarize the navigation, contact and timing measurements
            summary = dict(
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
            with (out / 'summary.csv').open('w', newline='') as f:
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
