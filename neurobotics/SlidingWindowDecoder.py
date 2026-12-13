
from collections import deque


#decode binary spikes into a bounded nonnegative motor activation
#the bidirectional decoder combines two such channels for each wheel
class SlidingWindowDecoder:
    """decodes recent binary spike activity into firing rates, normalized activations and motor velocities"""

    def __init__(
        self,
        window_steps=10,
        dt=0.032,
        reference_frequency=31.25,
        max_velocity=6.28
    ):
        """initializes decoder parameters and a fixed-length spike history"""

        #store decoder parameters
        self.window_steps = window_steps
        self.dt = dt
        self.reference_frequency = reference_frequency
        self.max_velocity = max_velocity

        #window duration in seconds = number of samples * timestep
        #the final network explicitly uses six samples, despite the reusable default of ten
        #calculate total window duration
        self.window_duration = window_steps * dt

        #a bounded deque automatically removes the oldest sample when full
        #zero padding makes the initial firing rate start from rest
        #initialise spike history with zeros
        self.spike_history = deque(
            [0] * window_steps,
            maxlen=window_steps
        )

    def step(self, spike):
        """updates the spike history and returns the decoded velocity, firing rate and activation"""

        #append newest spike and discard oldest spike
        self.spike_history.append(spike)

        #count spikes within the current window
        spike_count = sum(self.spike_history)

        #firing rate in hz = spike count / (window_steps * dt)
        #estimate recent firing frequency
        firing_rate = spike_count / self.window_duration

        #activation = firing rate / reference frequency
        #with reference frequency = 1/dt this equals spike count / window_steps
        #normalise firing frequency
        activation = firing_rate / self.reference_frequency

        #clip activation between zero and one
        activation = max(0.0, min(1.0, activation))

        #velocity = activation * maximum wheel velocity
        #six samples give velocity increments of 6.28 / 6 = 1.0467 rad/s
        #convert activation into motor velocity
        velocity = activation * self.max_velocity

        #preserve return order for the bidirectional decoder
        return velocity, firing_rate, activation

    def reset(self):
        """clears the accumulated spike history and restores the decoder to its initial state"""

        #clear all previous spike activity
        self.spike_history.clear()
        self.spike_history.extend([0] * self.window_steps)
