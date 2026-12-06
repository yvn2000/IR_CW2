
# Task 1: BBR controller for the Lab 4 e-Puck world.
from controller import Robot


# Speeds and sensor thresholds used for our Webots tests.
TIME_LIMIT_S = 60.0
BASE_SPEED = 1.8
TURN_SPEED = 1.45
MAX_SPEED = 6.28
START_ALIGNMENT_STEPS = 58

BLACK_LEVEL = 600.0
CUE_CONFIRM_STEPS = 3

WALL_GAIN = 0.00045
MAX_STEER = 0.65
SIDE_WALL_PRESENT = 220.0
SIDE_OPEN_LEVEL = 180.0

JUNCTION_MIN_CORRIDOR_STEPS = 120
JUNCTION_SIDE_OPEN_STEPS = 6
JUNCTION_FRONT_MAX = 1500.0


JUNCTION_APPROACH_STEPS = 48
JUNCTION_APPROACH_SPEED = 1.5
JUNCTION_APPROACH_FRONT_LIMIT = 700.0
TURN_STEPS = 45

FRONT_HAZARD = 1650.0
FRONT_CRITICAL = 2600.0
REVERSE_STEPS = 10
RECOVERY_TURN_STEPS = 12


END_APPROACH_FRONT = 220.0
END_SLOW_FRONT = 125.0
END_SLOW_SPEED = 0.8
END_CONFIRM_STEPS = 2
END_MIN_AFTER_TURN_STEPS = 270
END_CLEAR_FRONT = 110.0
LOG_EVERY = 20


def clamp(value, low, high):
    return max(low, min(high, value))


class AlignmentBehaviour:
    def __init__(self):
        self.activation = 1.0
        self.steps = 0

    def command(self):
        if self.activation < 0.5:
            return None
        self.steps += 1
        if self.steps > START_ALIGNMENT_STEPS:
            self.activation = 0.0
            print("ALIGNMENT_COMPLETE", flush=True)
            return (0.0, 0.0)
        return (-TURN_SPEED, TURN_SPEED)


# The cue stays active after the robot passes the black marker.
class CueBehaviour:

    def __init__(self):
        self.activation = 0.0
        self.consecutive_dark = 0

    def update(self, gs):
        if self.activation >= 0.5:
            return
        if min(gs) < BLACK_LEVEL:
            self.consecutive_dark += 1
            if self.consecutive_dark >= CUE_CONFIRM_STEPS:
                self.activation = 1.0
                print("CUE_BEHAVIOUR_ACTIVATED", flush=True)
        else:
            self.consecutive_dark = 0

    def active(self):
        return self.activation >= 0.5


class ForwardBehaviour:
    def command(self):
        return (BASE_SPEED, BASE_SPEED)


# Adjust wheel speeds depending on which wall is closer.
class CorridorBehaviour:

    def command(self, ps):
        left_pressure = 0.65 * ps[6] + 0.35 * ps[5]
        right_pressure = 0.65 * ps[1] + 0.35 * ps[2]
        if max(left_pressure, right_pressure) < 120.0:
            return None
        correction = clamp(WALL_GAIN * (left_pressure - right_pressure),
                           -MAX_STEER, MAX_STEER)

        return (BASE_SPEED + correction, BASE_SPEED - correction)


# Recognise the junction, move into it, then turn.
class JunctionBehaviour:

    def __init__(self, cue):
        self.cue = cue
        self.activation = 0.0
        self.phase = "seek"
        self.finished = False
        self.corridor_seen = False
        self.corridor_steps = 0
        self.walled_steps = 0
        self.open_steps = 0
        self.approach_steps = 0
        self.turn_steps = 0

    def update(self, ps, alignment_done):
        if not alignment_done or self.phase != "seek":
            return
        left_side, right_side = ps[5], ps[2]
        left_front, right_front = ps[6], ps[1]
        front = max(ps[0], ps[7])

        self.corridor_steps += 1
        if left_side > SIDE_WALL_PRESENT and right_side > SIDE_WALL_PRESENT:
            self.walled_steps += 1
        else:
            self.walled_steps = max(0, self.walled_steps - 1)
        if self.walled_steps >= 8:
            self.corridor_seen = True

        open_left = left_side < SIDE_OPEN_LEVEL and left_front < 600.0
        open_right = right_side < SIDE_OPEN_LEVEL and right_front < 600.0
        if (self.corridor_seen
                and self.corridor_steps >= JUNCTION_MIN_CORRIDOR_STEPS
                and open_left and open_right
                and front < JUNCTION_FRONT_MAX):
            self.open_steps += 1
        else:
            self.open_steps = 0

        if self.open_steps >= JUNCTION_SIDE_OPEN_STEPS:
            self.activation = 1.0
            self.phase = "approach"
            self.approach_steps = 0
            print("JUNCTION_BEHAVIOUR_ACTIVATED", flush=True)

    def turning(self):
        return self.phase == "turn"

    def command(self, ps):
        if self.activation < 0.5:
            return None

        if self.phase == "approach":


            if (self.approach_steps < JUNCTION_APPROACH_STEPS
                    and max(ps[0], ps[7]) < JUNCTION_APPROACH_FRONT_LIMIT):
                self.approach_steps += 1
                return (JUNCTION_APPROACH_SPEED, JUNCTION_APPROACH_SPEED)
            self.phase = "turn"
            print("JUNCTION_TURN_STARTED", flush=True)

        if self.phase == "turn":
            self.turn_steps += 1
            if self.turn_steps > TURN_STEPS:
                self.activation = 0.0
                self.finished = True
                self.phase = "finished"
                print("JUNCTION_TURN_COMPLETE (verify visually)", flush=True)
                return (BASE_SPEED, BASE_SPEED)
            if self.cue.active():
                return (TURN_SPEED, -TURN_SPEED)
            return (-TURN_SPEED, TURN_SPEED)

        return None


# Reverse and turn when an obstacle is too close.
class SafetyBehaviour:

    def __init__(self):
        self.activation = 0.0
        self.steps_remaining = 0
        self.recover_left = True

    def command(self, ps, turning):
        limit = FRONT_CRITICAL if turning else FRONT_HAZARD
        left_front = max(ps[6], ps[7])
        right_front = max(ps[0], ps[1])

        if self.steps_remaining > 0:
            self.steps_remaining -= 1
            if self.steps_remaining >= RECOVERY_TURN_STEPS:
                return (-1.0, -1.0)
            if self.recover_left:
                return (-TURN_SPEED, TURN_SPEED)
            return (TURN_SPEED, -TURN_SPEED)

        if max(left_front, right_front) < limit:
            self.activation = 0.0
            return None

        self.activation = 1.0
        self.steps_remaining = REVERSE_STEPS + RECOVERY_TURN_STEPS
        self.recover_left = right_front > left_front
        print("SAFETY_RECOVERY_ACTIVATED", flush=True)
        return (-1.0, -1.0)


# Slow down and stop near the end of the chosen arm.
class EndOfArmBehaviour:

    def __init__(self):
        self.activation = 0.0
        self.forward_steps = 0
        self.clear_path_seen = False
        self.end_readings = 0

    def observe(self, ps, junction_finished, moving_forward):
        if self.activation >= 0.5 or not junction_finished:
            return
        if not moving_forward:
            return

        self.forward_steps += 1
        front = max(ps[0], ps[7])
        if front < END_CLEAR_FRONT:
            self.clear_path_seen = True

        if (self.clear_path_seen
                and self.forward_steps >= END_MIN_AFTER_TURN_STEPS
                and front >= END_APPROACH_FRONT):
            self.end_readings += 1
        else:
            self.end_readings = 0

        if self.end_readings >= END_CONFIRM_STEPS:
            self.activation = 1.0
            print("END_OF_ARM_STOP: verify reward zone visually", flush=True)

    def slow_down(self, ps, command, moving_forward):
        if not moving_forward or not self.clear_path_seen:
            return command
        if self.forward_steps < END_MIN_AFTER_TURN_STEPS - 30:
            return command
        front = max(ps[0], ps[7])
        if front < END_SLOW_FRONT:
            return command

        greatest = max(abs(command[0]), abs(command[1]), 0.001)
        scale = min(1.0, END_SLOW_SPEED / greatest)
        return (command[0] * scale, command[1] * scale)

    def command(self):
        if self.activation >= 0.5:
            return (0.0, 0.0)
        return None


# Read the sensors and set up the two wheel motors.
robot = Robot()
TIME_STEP = int(robot.getBasicTimeStep())

proximity_sensors = []
for i in range(8):
    sensor = robot.getDevice("ps" + str(i))
    sensor.enable(TIME_STEP)
    proximity_sensors.append(sensor)

ground_sensors = []
for i in range(3):
    sensor = robot.getDevice("gs" + str(i))
    sensor.enable(TIME_STEP)
    ground_sensors.append(sensor)

left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
for motor in (left_motor, right_motor):
    motor.setPosition(float("inf"))
    motor.setVelocity(0.0)


def drive(left, right):
    left_motor.setVelocity(clamp(left, -MAX_SPEED, MAX_SPEED))
    right_motor.setVelocity(clamp(right, -MAX_SPEED, MAX_SPEED))


forward = ForwardBehaviour()
align = AlignmentBehaviour()
cue = CueBehaviour()
corridor = CorridorBehaviour()
junction = JunctionBehaviour(cue)
safety = SafetyBehaviour()
end_of_arm = EndOfArmBehaviour()

print("BBR controller initialised successfully!", flush=True)
print("START_ALIGNMENT", flush=True)
steps = 0
max_steps = int(TIME_LIMIT_S * 1000 / TIME_STEP)


# Check the behaviours every simulation step and choose the wheel command.
while robot.step(TIME_STEP) != -1 and steps < max_steps:
    ps = [sensor.getValue() for sensor in proximity_sensors]
    gs = [sensor.getValue() for sensor in ground_sensors]

    cue.update(gs)
    alignment_command = align.command()
    junction.update(ps, align.activation < 0.5)


    command = forward.command()
    name = "FORWARD"
    corridor_command = corridor.command(ps)
    if corridor_command is not None:
        command, name = corridor_command, "CORRIDOR"

    if alignment_command is not None:
        command, name = alignment_command, "ALIGNMENT"
    else:


        rescue_command = safety.command(ps, junction.turning())
        if rescue_command is not None:
            command, name = rescue_command, "SAFETY"
        else:
            junction_command = junction.command(ps)
            if junction_command is not None:
                command = junction_command
                if junction.phase == "approach":
                    name = "JUNCTION_APPROACH"
                elif junction.phase == "turn":
                    name = "JUNCTION_RIGHT" if cue.active() else "JUNCTION_LEFT"
                else:
                    name = "POST_TURN"

    advancing = name in ("FORWARD", "CORRIDOR")
    end_of_arm.observe(ps, junction.finished, advancing)
    command = end_of_arm.slow_down(ps, command, advancing)
    stop_command = end_of_arm.command()
    if stop_command is not None:
        command, name = stop_command, "END_OF_ARM_STOP"

    drive(*command)

    if steps % LOG_EVERY == 0:
        print(
            "Step", steps,
            "|", name,
            "| cue", cue.activation,
            "| junction", junction.activation,
            "| front", round(max(ps[0], ps[7])),
            "| sides", [round(ps[5]), round(ps[2])],
            "| ground", [round(v) for v in gs],
            "| wheels", [round(v, 2) for v in command],
            flush=True,
        )

    if end_of_arm.activation >= 0.5:
        print("TRIAL_STOPPED_AT_END: check reward-zone position", flush=True)
        break
    steps += 1

drive(0.0, 0.0)
if end_of_arm.activation < 0.5:
    print("TRIAL_TIMEOUT: end of arm not confirmed", flush=True)
