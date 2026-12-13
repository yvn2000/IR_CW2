
import math


#store the minimum and maximum x and z coordinates of each wall
WALLS = {
    'front': (-.452842, .447158, -.272401, -.212401),
    'left_end': (-.447842, -.417842, -.452401, .447599),
    'right_end': (.422158, .452158, -.452401, .447599),
    'back': (-.452842, .447158, .422599, .452599),
    'stem_left': (-.095, -.045, -.077, .423),
    'stem_right': (.062, .112, -.069, .431),
    'branch_left': (-.444, -.044, -.107401, -.057401),
    'branch_right': (.061, .461, -.107401, -.057401),
    'outer_front': (-.452842, .447158, -.447401, -.417401)
}

#associate the geometric wall labels with their corresponding webots node names
WALL_NAMES = dict(zip(
    WALLS,
    [
        'red box(8)',
        'red box(2)',
        'red box(3)',
        'red box(1)',
        'red box(5)',
        'red box(4)',
        'red box(6)',
        'red box(7)',
        'red box'
    ]
))


def clip(v):
    """restricts a value to the interval between zero and one"""

    return max(0., min(1., v))


class MazeGeometry:
    """represents the maze geometry and provides navigation and contact measurements"""

    def __init__(self, goal_x=.36):
        """initializes the horizontal threshold used to identify goal completion"""

        if not .12 < goal_x <= .36:
            raise ValueError('unsupported goal threshold')

        self.goal_x = goal_x

    def branch(self, x, z):
        """identifies whether the robot has entered the left or right branch"""

        #only classify branches when the robot is within the horizontal corridor
        if -.212401 <= z <= -.107401:
            return (
                'left' if x <= -.12
                else 'right' if x >= .12
                else ''
            )

        return ''

    def goal(self, x, z):
        """identifies whether the robot has reached either goal region"""

        return self.branch(x, z) if abs(x) >= self.goal_x else ''

    #estimate progress along the intended corridor and branch instead of straight line distance
    def progress(self, x, z, target):
        """calculates normalized navigation progress towards the intended goal"""

        if (
            target not in ('left', 'right')
            or not all(map(math.isfinite, (x, z)))
        ):
            raise ValueError('invalid pose or target')

        #reaching the intended goal guarantees maximum progress
        if self.goal(x, z) == target:
            return 1.

        #represent the intended branch using a directional multiplier
        d = -1 if target == 'left' else 1

        #calculate forward progress along the main corridor
        v = max(0., min(.509901, .35 - z))

        #gradually introduce horizontal progress as the robot approaches the junction
        g = clip((-.107401 - z) / .0525)

        #normalize combined corridor and branch progress by the intended route length
        return clip(
            (v + g * d * (x - .0085))
            / (.509901 + self.goal_x - d * .0085)
        )

    def distances(self, x, z):
        """calculates the shortest distance from the robot centre to each wall rectangle"""

        #calculate the distance to the nearest point of each rectangular wall
        return {
            n: math.hypot(
                max(a - x, 0, x - b),
                max(c - z, 0, z - d)
            )
            for n, (a, b, c, d) in WALLS.items()
        }

    def candidates(self, x, z, margin=.01):
        """identifies nearby walls that may require contact point queries"""

        if margin < 0:
            raise ValueError('negative margin')

        #include walls within the robot radius plus an additional safety margin
        return [
            n
            for n, v in self.distances(x, z).items()
            if v <= .037 + margin
        ]

    #classify wall contacts from contact point height and proximity to known wall rectangles
    def geometric_contact(self, raw):
        """detects wall contact using contact point coordinates and known wall boundaries"""

        #exclude low contact points and allow a small tolerance around each wall
        return any(
            y > .003
            and any(
                a - .003 <= x <= b + .003
                and c - .003 <= z <= d + .003
                for a, b, c, d in WALLS.values()
            )
            for x, y, z, *_ in raw
        )

    def matched_walls(self, raw, wall_points, names=None):
        """identifies contacted walls by matching robot and wall contact point coordinates"""

        #wall_points is a callable so live queries can be restricted to candidates
        return [
            n
            for n in (WALLS if names is None else names)
            if any(
                math.dist(p[:3], q) <= 1e-6
                for q in wall_points(n)
                for p in raw
            )
        ]
