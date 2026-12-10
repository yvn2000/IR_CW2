import numpy as np


class SensorNormalizer:
    def __init__(self, ps_min=67.19, ps_max=800., white=846., black=300., method='minmax', steepness=4.):
        if not ps_max > ps_min or not white > black or steepness <= 0:
            raise ValueError('invalid calibration')
        if method not in ('minmax', 'symmetric', 'sigmoid', 'tanh'):
            raise ValueError('unknown normalization method')
        self.ps_min, self.ps_max = ps_min, ps_max
        self.white, self.black = white, black
        self.method, self.steepness = method, steepness

    def normalize(self, proximity, ground):
        p, g = np.asarray(proximity, dtype=float), np.asarray(ground, dtype=float)
        if p.shape != (8,) or g.shape != (3,) or not np.all(np.isfinite(np.r_[p,g])):
            raise ValueError('expected eight proximity and three ground readings')
        #scale eight proximity and three individual ground readings using measured calibration values
        u = np.r_[(p-self.ps_min)/(self.ps_max-self.ps_min), (self.white-g)/(self.white-self.black)]
        #the selected controller clips minmax inputs to zero through one with dark ground near one
        if self.method == 'minmax':
            return np.clip(u, 0, 1)
        if self.method == 'symmetric':
            return 2*np.clip(u, 0, 1)-1
        z = self.steepness*(u-.5)
        if self.method == 'sigmoid':
            return 1/(1+np.exp(-np.clip(z,-700,700)))
        return np.tanh(z)
