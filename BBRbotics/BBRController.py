
#task 1: integrated bbr controller for the lab 4 e-puck world
#retains the groupmate's clamp utility and behaviour command convention
#navigation equations and calibration come from the previously evaluated controller
import math


BASE_SPEED = 3.14
MAX_SPEED = 6.28

WALL_GAIN = .0025
DIAGONAL_GAIN = .01
SIDE_TARGET = 250

FRONT_HAZARD = 600
AVOIDANCE_RANGE = 1400

GROUND_WHITE = 846
GROUND_RANGE = 546


CALIBRATION = {
    'follow_left': [
        (164.1, 82.7),
        (211.5, 109.0),
        (284.4, 127.1),
        (378.0, 164.0),
        (771.9, 232.5)
    ],

    'follow_right': [
        (147.0, 66.8),
        (184.6, 98.9),
        (233.3, 116.1),
        (325.1, 143.5),
        (485.6, 197.3)
    ],
}


#interpolate the expected diagonal reading for the current wall distance
def expected_diagonal(mode, side):
    points = CALIBRATION[mode]

    if side <= points[0][0]:
        return points[0][1]

    if side >= points[-1][0]:
        return points[-1][1]

    #find the two calibration points surrounding the current sensor reading
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= side <= x1:
            return y0 + (side - x0) * (y1 - y0) / (x1 - x0)

    raise RuntimeError('invalid proximity reading')


def clamp(value, low, high):
    return max(low, min(high, value))


def clip(v):
    return clamp(v, -MAX_SPEED, MAX_SPEED)


def suppress(lower, higher):
    if higher is None:
        return lower

    return higher


class ForwardBehaviour:
    """provides the default forward locomotion command"""

    def command(self):
        return (BASE_SPEED, BASE_SPEED)

    step = command


#combine wall distance and diagonal alignment errors
def spatial_output(ps, mode):
    left = mode == 'follow_left'

    #select the proximity sensors corresponding to the wall being followed
    if left:
        side = ps[5]
        diagonal = ps[6]
    else:
        side = ps[2]
        diagonal = ps[1]

    correction = (
        WALL_GAIN * (side - SIDE_TARGET)
        + DIAGONAL_GAIN * (diagonal - expected_diagonal(mode, side))
    )

    #reverse the steering correction when following the right wall
    if left:
        correction = correction * 1
    else:
        correction = correction * -1

    return clip(BASE_SPEED + correction), clip(BASE_SPEED - correction)


class CorridorBehaviour:
    """maintains navigation along the left wall"""

    def command(self, ps):
        return spatial_output(ps, 'follow_left')

    step = command


class RightWallFollowing:
    """maintains right-wall following after detecting the ground marker"""

    def __init__(self, threshold=.5):
        if not 0 < threshold <= 1:
            raise ValueError('invalid ground threshold')

        self.threshold = threshold
        self.reset()

    def reset(self):
        self._active = False

    def command(self, ps, ground_activation):
        #activate the ongoing sensorimotor behaviour until reset
        if ground_activation >= self.threshold:
            self._active = True

        if self._active:
            return spatial_output(ps, 'follow_right')

        return None

    step = command


class SafetyBehaviour:
    """provides obstacle avoidance with the highest behaviour priority"""

    def command(self, ps):
        ol = max(ps[5:8])
        oright = max(ps[0:3])

        if max(ol, oright) <= FRONT_HAZARD:
            return None

        #scale obstacle activation according to the proximity readings
        dl = max(0., min(1., (ol - FRONT_HAZARD) / AVOIDANCE_RANGE))
        dr = max(0., min(1., (oright - FRONT_HAZARD) / AVOIDANCE_RANGE))

        #reduce forward speed and steer away from the stronger obstacle reading
        base = BASE_SPEED * (1 - max(dl, dr))
        correction = BASE_SPEED * (dl - dr)

        return clip(base + correction), clip(base - correction)

    step = command


#retain the original class names for existing imports
ForwardLocomotion = ForwardBehaviour
LeftWallFollowing = CorridorBehaviour
ObstacleAvoidance = SafetyBehaviour


class BBRController:
    """combines the individual behaviours using subsumption arbitration"""

    def __init__(self, ground_threshold=.5):
        self.forward = ForwardBehaviour()
        self.left_wall = CorridorBehaviour()
        self.right_wall = RightWallFollowing(ground_threshold)
        self.avoidance = SafetyBehaviour()

    def reset(self):
        self.right_wall.reset()

    def step(self, proximity, ground):
        #validate the number of sensor readings before processing them
        if len(proximity) != 8 or len(ground) != 3:
            raise ValueError(
                'expected eight finite proximity and three finite ground readings'
            )

        #reject invalid numerical readings such as infinity and nan
        for v in (*proximity, *ground):
            if not math.isfinite(v):
                raise ValueError(
                    'expected eight finite proximity and three finite ground readings'
                )

        #normalize the average ground reading to the range from zero to one
        g = max(0., min(1., (GROUND_WHITE - sum(ground) / 3) / GROUND_RANGE))

        forward = self.forward.step()
        left = self.left_wall.step(proximity)
        right = self.right_wall.step(proximity, g)
        avoid = self.avoidance.step(proximity)

        #higher priority motor commands suppress lower priority commands
        output = suppress(forward, left)
        output = suppress(output, right)
        output = suppress(output, avoid)

        if avoid is not None:
            controlling_behaviour = 'avoidance'
        elif right is not None:
            controlling_behaviour = 'follow_right'
        else:
            controlling_behaviour = 'follow_left'

        #diagnostics are not used for arbitration or future control
        diagnostics = dict(
            ground_activation=g,
            forward_output=forward,
            left_output=left,
            right_output=right,
            avoidance_output=avoid,
            right_active=right is not None,
            avoidance_active=avoid is not None,
            controlling_behaviour=controlling_behaviour
        )

        return *output, diagnostics
