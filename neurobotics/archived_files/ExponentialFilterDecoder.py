
import numpy as np


class ExponentialFilterDecoder:
    """converts incoming spikes into motor velocities using exponential filtering"""

    def __init__(
        self,
        dt=0.032,
        tau=0.1,
        max_velocity=6.28
    ):
        """initializes the decoder parameters and exponential decay factor"""

        #validate parameters
        if dt <= 0:
            raise ValueError("Timestep must be positive")

        if tau <= 0:
            raise ValueError("Time constant must be positive")

        if max_velocity <= 0:
            raise ValueError("Maximum velocity must be positive")

        #store decoder parameters
        self.dt = dt
        self.tau = tau
        self.max_velocity = max_velocity

        #calculate maximum firing frequency
        self.max_firing_rate = 1.0 / self.dt

        #calculate exponential decay factor
        self.alpha = np.exp(-self.dt / self.tau)

        #initialise decoder state
        self.reset()

    def step(self, spike):
        """updates the filtered activation and calculates the corresponding motor velocity"""

        #validate incoming spike
        if spike not in (0, 1):
            raise ValueError("Spike must be either 0 or 1")

        #update filtered activation
        self.activation = (
            self.alpha * self.activation
            + (1.0 - self.alpha) * spike
        )

        #calculate estimated firing rate
        firing_rate = (
            self.activation * self.max_firing_rate
        )

        #calculate motor velocity
        velocity = (
            self.activation * self.max_velocity
        )

        #return decoder outputs
        return firing_rate, self.activation, velocity

    def reset(self):
        """resets the decoder state so previous spikes no longer influence its output"""

        #clear previous filtered activity
        self.activation = 0.0
