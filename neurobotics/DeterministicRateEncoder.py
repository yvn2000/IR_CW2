
import math


class DeterministicRateEncoder:
    """converts normalized sensory inputs into deterministic spike sequences with proportional firing rates"""

    def __init__(self, max_frequency=25.0, dt=0.032):
        """initializes the encoder frequency, simulation timestep and phase accumulator"""

        #ensure that the encoder cannot generate more than one spike per timestep
        if not (math.isfinite(dt) and dt > 0 and 0 <= max_frequency * dt <= 1):
            raise ValueError('invalid encoder frequency or timestep')

        self.max_frequency = float(max_frequency)
        self.dt = float(dt)

        self.reset()

    def reset(self):
        """clears the accumulated encoder phase"""

        self.phase = 0.0

    def step(self, value):
        """generates a sensory spike and returns the corresponding target firing frequency"""

        #validate the normalized sensory input
        value = float(value)

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('encoder input must be finite and in [0, 1]')

        #convert normalized sensory intensity into a target firing frequency
        frequency = value * self.max_frequency

        #accumulate a fraction of the next spike according to the target frequency
        self.phase += frequency * self.dt

        #generate a spike when the accumulated phase reaches one
        #use a small tolerance to account for floating point rounding errors
        spike = int(self.phase >= 1 - 1e-12)

        #retain the remaining phase after spike generation without allowing negative values
        self.phase = max(0.0, self.phase - spike)

        return spike, frequency
