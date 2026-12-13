
from controller import Robot
from pathlib import Path
import json
import sys
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ERbotics'))

from MLP import MLP
from SensorNormalizer import SensorNormalizer


class Controller:
    """controls the robot using the selected evolved neural network"""

    def __init__(self):
        #load the frozen validation selected genome without running evolution
        self.config = json.loads(
            Path(__file__).with_name('genome.json').read_text()
        )

        self.network = MLP(**self.config['network'])
        self.network.set_genome(self.config['genome'])

        self.normalizer = SensorNormalizer(**self.config['normalizer'])

        self.robot = Robot()
        self.time_step = 32

        if self.time_step % self.robot.getBasicTimeStep():
            raise RuntimeError('incompatible basic timestep')

        #retrieve the sensory devices and wheel motors
        self.proximity_sensors = []
        self.ground_sensors = []
        self.motors = []

        for i in range(8):
            self.proximity_sensors.append(
                self.robot.getDevice('ps' + str(i))
            )

        for i in range(3):
            self.ground_sensors.append(
                self.robot.getDevice('gs' + str(i))
            )

        for n in ('left', 'right'):
            self.motors.append(
                self.robot.getDevice(n + ' wheel motor')
            )

        for sensor in self.proximity_sensors + self.ground_sensors:
            sensor.enable(self.time_step)

        #configure the motors for velocity control
        for motor in self.motors:
            motor.setPosition(float('inf'))
            motor.setVelocity(0.)

    def sense_compute_and_actuate(self):
        """reads sensors, computes neural outputs and applies wheel commands"""

        #convert raw sensor readings into bounded neural inputs
        inputs = self.normalizer.normalize(
            [s.getValue() for s in self.proximity_sensors],
            [s.getValue() for s in self.ground_sensors]
        )

        #map signed neural outputs to the permitted wheel speed range
        wheels = np.clip(
            self.network.propagate_forward(inputs),
            -1,
            1
        ) * 6.28

        #stop the robot if the network produces an invalid motor command
        if not np.isfinite(wheels).all():
            for motor in self.motors:
                motor.setVelocity(0.)

            raise ValueError('nonfinite motor output')

        for motor, value in zip(self.motors, wheels):
            motor.setVelocity(float(value))

    def run_robot(self):
        """settles the robot before starting the continuous control loop"""

        #allow the robot physics and sensors to settle before navigation
        for _ in range(32):
            if self.robot.step(self.time_step) == -1:
                sys.exit(0)

        self.network.reset()

        while self.robot.step(self.time_step) != -1:
            self.sense_compute_and_actuate()


if __name__ == "__main__":
    Controller().run_robot()
