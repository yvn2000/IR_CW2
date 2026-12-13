
import numpy as np


class SensorNormalizer:
    """normalizes raw proximity and ground sensor readings for neural network inputs"""

    def __init__(
        self,
        ps_min=67.19,
        ps_max=800.,
        white=846.,
        black=300.,
        method='minmax',
        steepness=4.
    ):
        """initializes the sensor calibration values and normalization method"""

        #ensure the calibration ranges and activation steepness are valid
        if not ps_max > ps_min or not white > black or steepness <= 0:
            raise ValueError('invalid calibration')

        if method not in ('minmax', 'symmetric', 'sigmoid', 'tanh'):
            raise ValueError('unknown normalization method')

        self.ps_min = ps_min
        self.ps_max = ps_max

        self.white = white
        self.black = black

        self.method = method
        self.steepness = steepness

    def normalize(self, proximity, ground):
        """converts eleven raw sensor readings into normalized neural network inputs"""

        p, g = (
            np.asarray(proximity, dtype=float),
            np.asarray(ground, dtype=float)
        )

        #validate the number of sensor readings and reject nonfinite values
        if (
            p.shape != (8,)
            or g.shape != (3,)
            or not np.all(np.isfinite(np.r_[p, g]))
        ):
            raise ValueError('expected eight proximity and three ground readings')

        #scale eight proximity and three individual ground readings using measured calibration values
        u = np.r_[
            (p - self.ps_min) / (self.ps_max - self.ps_min),
            (self.white - g) / (self.white - self.black)
        ]

        #the selected controller clips minmax inputs to zero through one with dark ground near one
        if self.method == 'minmax':
            return np.clip(u, 0, 1)

        #symmetric normalization maps the clipped values to the interval [-1, 1]
        if self.method == 'symmetric':
            return 2 * np.clip(u, 0, 1) - 1

        #centre the scaled readings and control the steepness of the nonlinear mappings
        z = self.steepness * (u - .5)

        #sigmoid normalization smoothly maps readings to values between zero and one
        if self.method == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -700, 700)))

        #tanh normalization smoothly maps readings to values between minus one and one
        return np.tanh(z)
