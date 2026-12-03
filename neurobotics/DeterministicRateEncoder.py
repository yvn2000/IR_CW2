import math


class DeterministicRateEncoder:
    def __init__(self, max_frequency=25.0, dt=0.032):
        if not (math.isfinite(dt) and dt > 0 and 0 <= max_frequency * dt <= 1):
            raise ValueError('invalid encoder frequency or timestep')
        self.max_frequency = float(max_frequency)
        self.dt = float(dt)
        self.reset()

    def reset(self):
        self.phase = 0.0

    def step(self, value):
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('encoder input must be finite and in [0, 1]')
        frequency = value * self.max_frequency
        self.phase += frequency * self.dt
        spike = int(self.phase >= 1 - 1e-12)
        self.phase = max(0.0, self.phase - spike)
        return spike, frequency
