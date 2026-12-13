
from controller import Robot
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'BBRbotics'))

from BBRController import BBRController


def main():
    """runs the final behaviour-based controller in webots"""

    robot = Robot()
    dt = int(robot.getBasicTimeStep())

    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')

    left_motor = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")

    motors = (left_motor, right_motor)

    proximity_sensors = []
    ground_sensors = []

    for i in range(8):
        proximity_sensors.append(robot.getDevice(f'ps{i}'))

    for i in range(3):
        ground_sensors.append(robot.getDevice(f'gs{i}'))

    #configure the motors for continuous velocity control
    for motor in motors:
        motor.setPosition(float('inf'))
        motor.setVelocity(0.)

    for sensor in proximity_sensors + ground_sensors:
        sensor.enable(dt)

    #allow the robot and sensors to settle before navigation
    for _ in range(32):
        if robot.step(dt) == -1:
            return

    def drive(left, right):
        left_motor.setVelocity(left)
        right_motor.setVelocity(right)

    controller = BBRController(ground_threshold=.5)

    while True:
        proximity = []
        ground = []

        for s in proximity_sensors:
            proximity.append(s.getValue())

        for s in ground_sensors:
            ground.append(s.getValue())

        #calculate and apply wheel velocities using the current sensor readings
        left, right, _ = controller.step(proximity, ground)

        drive(left, right)

        if robot.step(dt) == -1:
            break


if __name__ == '__main__':
    main()
