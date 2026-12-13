
from controller import Robot
from pathlib import Path
import sys
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ERbotics'))

from TrainingProtocol import encode, drain, tick
from MLP import MLP
from DeepMLP import DeepMLP
from RNN import RNN
from CTRNN import CTRNN
from SensorNormalizer import SensorNormalizer


class Controller:
    """executes robot trials using configurations received from the supervisor"""

    #keep trial state local to the execution loop
    def run_robot(self):
        """manages trial preparation, neural updates and telemetry transmission"""

        robot = Robot()

        DT = .032
        time_step = 32

        if time_step % robot.getBasicTimeStep():
            raise RuntimeError('incompatible basic timestep')

        #initialize communication with the supervisor
        receiver = robot.getDevice('receiver')
        emitter = robot.getDevice('emitter')

        receiver.enable(time_step)

        motors = []
        proximity_sensors = []
        ground_sensors = []

        for n in ('left', 'right'):
            motors.append(robot.getDevice(n + ' wheel motor'))

        for i in range(8):
            proximity_sensors.append(robot.getDevice('ps' + str(i)))

        for i in range(3):
            ground_sensors.append(robot.getDevice('gs' + str(i)))

        for sensor in proximity_sensors + ground_sensors:
            sensor.enable(time_step)

        for motor in motors:
            motor.setPosition(float('inf'))

        def drive(values):
            """applies the supplied wheel velocity commands"""

            for motor, value in zip(motors, values):
                motor.setVelocity(float(value))

        drive([0, 0])

        #initialize the trial and controller state
        trial = -1

        network = None
        bbr = None

        #initialize optional sensory modifications for memory experiments
        mask_ground = False
        cue_profile = None
        cue_start = 0

        active = False
        previous = None
        seq = 0

        while robot.step(time_step) != -1:
            try:
                for p in drain(receiver):
                    kind = p['kind']

                    #prepare a new trial only if its identifier is newer
                    if kind == 'prepare' and p['trial'] > trial:
                        active = False
                        previous = None

                        drive([0, 0])

                        trial = p['trial']

                        mask_ground = p.get('mask_ground', False)
                        cue_profile = p.get('cue_profile')
                        cue_start = p.get('cue_start', 0)

                        bbr = None

                        #use the behaviour-based controller for diagnostic trials
                        if p['architecture'] == 'BBR_DIAGNOSTIC':
                            sys.path.insert(
                                0,
                                str(
                                    Path(__file__).resolve().parents[2]
                                    / 'BBRbotics'
                                )
                            )

                            from BBRController import BBRController

                            bbr = BBRController()
                            network = MLP()

                        else:
                            #construct the requested neural architecture
                            network = {
                                'MLP': MLP,
                                'DeepMLP': DeepMLP,
                                'RNN': RNN,
                                'CTRNN': CTRNN
                            }[p['architecture']](**p['network'])

                        if bbr is None:
                            network.set_genome(p['genome'])

                        normalizer = SensorNormalizer(
                            **p['normalizer']
                        )

                        #confirm that the controller is ready for the trial
                        emitter.send(encode(
                            'ready',
                            trial,
                            genome_size=0 if bbr is not None else network.genome_size
                        ))

                    elif (
                        p['trial'] == trial
                        and kind == 'start'
                        and not active
                        and network is not None
                    ):
                        #clear internal controller state before navigation begins
                        network.reset()

                        if bbr is not None:
                            bbr.reset()

                        seq = 0
                        previous = None
                        active = True

                    elif p['trial'] == trial and kind == 'stop':
                        active = False
                        previous = None

                        drive([0, 0])

                        emitter.send(encode('stopped', trial))

                if active:
                    now = tick(robot, DT)

                    #report the previous motor command after its simulation interval
                    if previous is not None:
                        emitter.send(encode(
                            'sample',
                            trial,
                            seq=seq,
                            tick=now,
                            **previous
                        ))

                        seq += 1

                    else:
                        #report the initial neural state before the first update
                        emitter.send(encode(
                            'started',
                            trial,
                            tick=now,
                            hidden=network.hidden.tolist(),
                            state=network.state.tolist() if network.continuous else None
                        ))

                    proximity_values = [
                        s.getValue() for s in proximity_sensors
                    ]

                    ground_values = [
                        s.getValue() for s in ground_sensors
                    ]

                    #seq identifies the current motor command starting at zero
                    effective_ground = (
                        [normalizer.white] * 3
                        if mask_ground
                        else ground_values
                    )

                    if cue_profile is not None:
                        #replay the measured cue against a constant white baseline
                        k = seq - cue_start

                        effective_ground = (
                            cue_profile[k]
                            if 0 <= k < len(cue_profile)
                            else [normalizer.white] * 3
                        )

                    #calculate wheel commands using the active controller
                    if bbr is not None:
                        wheels = np.asarray(
                            bbr.step(proximity_values, ground_values)[:2]
                        )

                    else:
                        wheels = np.clip(
                            network.step(
                                normalizer.normalize(
                                    proximity_values,
                                    effective_ground
                                )
                            ),
                            -1,
                            1
                        ) * 6.28

                    #reject invalid motor commands before applying them
                    if not np.isfinite(wheels).all():
                        raise ValueError('nonfinite motor output')

                    drive(wheels)

                    #retain the current update for transmission after the next step
                    previous = dict(
                        ps=proximity_values,
                        gs=ground_values,
                        wheels=wheels.tolist(),
                        hidden=network.hidden.tolist(),
                        state=network.state.tolist() if network.continuous else None
                    )

            except Exception as exc:
                #stop the robot and notify the supervisor if execution fails
                active = False
                previous = None

                drive([0, 0])

                emitter.send(encode(
                    'error',
                    trial,
                    message=str(exc)
                ))


if __name__ == "__main__":
    Controller().run_robot()
