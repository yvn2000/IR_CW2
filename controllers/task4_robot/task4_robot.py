
from controller import Robot
from pathlib import Path
import sys
import time
import math


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Task4botics'))

from Evaluation import Adapter
from TrainingProtocol import encode, drain, tick


robot = Robot()

MS = 32
DT = .032

if robot.getBasicTimeStep() != MS:
    raise RuntimeError('expected 32 ms timestep')

#initialize communication with the shared evaluator
rx = robot.getDevice('receiver')
tx = robot.getDevice('emitter')

rx.enable(MS)

#retrieve the sensory devices and wheel motors
ps = [robot.getDevice(f'ps{i}') for i in range(8)]
gs = [robot.getDevice(f'gs{i}') for i in range(3)]

motors = [
    robot.getDevice(s + ' wheel motor')
    for s in ('left', 'right')
]

for s in ps + gs:
    s.enable(MS)

#configure the motors for velocity control
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.)


def drive(w):
    """applies the supplied wheel velocity commands"""

    for m, v in zip(motors, w):
        m.setVelocity(float(v))


#initialize the shared trial state
trial = -1
active = False
previous = None
model = None
seq = 0

while robot.step(MS) != -1:
    try:
        for p in drain(rx):

            #prepare a fresh controller for the requested robotic approach
            if p['kind'] == 'prepare' and p['trial'] > trial:
                active = False
                previous = None

                drive((0, 0))

                trial = p['trial']
                model = Adapter(p['approach'])

                tx.send(encode('ready', trial))

            elif (
                p['trial'] == trial
                and p['kind'] == 'start'
                and not active
            ):
                #reset the internal controller state before starting navigation
                model.model.reset()

                active = True
                previous = None
                seq = 0

            elif p['trial'] == trial and p['kind'] == 'stop':
                active = False
                previous = None

                drive((0, 0))

                tx.send(encode('stopped', trial))

        if active:
            now = tick(robot, DT)

            #report the command that produced the completed physical interval
            if previous is None:
                tx.send(encode(
                    'started',
                    trial,
                    tick=now
                ))

            else:
                tx.send(encode(
                    'sample',
                    trial,
                    seq=seq,
                    tick=now,
                    **previous
                ))

                seq += 1

            #retrieve live sensor readings before measuring computational cost
            a = [s.getValue() for s in ps]
            b = [s.getValue() for s in gs]

            #measure only the controller update for a consistent comparison
            t = time.perf_counter_ns()
            w = model.step(a, b)
            ns = time.perf_counter_ns() - t

            w = list(map(float, w))

            #ensure both motor commands are finite and within the permitted range
            if len(w) != 2 or not all(
                math.isfinite(v) and abs(v) <= 6.28 + 1e-9
                for v in w
            ):
                raise ValueError('invalid wheels')

            drive(w)

            #retain the current command and its measurements for the next sample
            previous = dict(
                ps=a,
                gs=b,
                wheels=w,
                update_ns=ns
            )

    except Exception as e:
        #stop the robot and notify the evaluator if execution fails
        active = False
        previous = None

        drive((0, 0))

        tx.send(encode(
            'error',
            trial,
            message=str(e)
        ))
