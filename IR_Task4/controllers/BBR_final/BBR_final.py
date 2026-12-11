from controller import Robot
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'BBRbotics'))
from BBRController import BBRController


def main():
    robot = Robot()
    dt = int(robot.getBasicTimeStep())
    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')
    left_motor = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")
    motors = (left_motor, right_motor)
    proximity_sensors = [robot.getDevice(f'ps{i}') for i in range(8)]
    ground_sensors = [robot.getDevice(f'gs{i}') for i in range(3)]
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
        left, right, _ = controller.step([s.getValue() for s in proximity_sensors], [s.getValue() for s in ground_sensors])
        drive(left, right)
        if robot.step(dt) == -1:
            break


if __name__ == '__main__':
    main()
