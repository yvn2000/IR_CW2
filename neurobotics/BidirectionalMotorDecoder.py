
from SlidingWindowDecoder import SlidingWindowDecoder


class BidirectionalMotorDecoder:
    """converts forward and reverse motor neuron spikes into signed wheel velocities"""

    def __init__(
        self,
        window_steps=10,
        dt=0.032,
        reference_frequency=31.25,
        max_velocity=6.28
    ):
        """initializes independent sliding window decoders for the four motor neurons"""

        #store maximum wheel velocity
        self.max_velocity = max_velocity

        #create independent decoders for each motor neuron
        self.left_forward = SlidingWindowDecoder(
            window_steps,
            dt,
            reference_frequency,
            max_velocity
        )

        self.left_reverse = SlidingWindowDecoder(
            window_steps,
            dt,
            reference_frequency,
            max_velocity
        )

        self.right_forward = SlidingWindowDecoder(
            window_steps,
            dt,
            reference_frequency,
            max_velocity
        )

        self.right_reverse = SlidingWindowDecoder(
            window_steps,
            dt,
            reference_frequency,
            max_velocity
        )

    def step(self, lf_spike, lr_spike, rf_spike, rr_spike):
        """decodes motor neuron spikes and returns signed wheel velocities and diagnostic measurements"""

        #decode the four motor neuron spikes
        _, lf_rate, lf_activation = self.left_forward.step(lf_spike)
        _, lr_rate, lr_activation = self.left_reverse.step(lr_spike)

        _, rf_rate, rf_activation = self.right_forward.step(rf_spike)
        _, rr_rate, rr_activation = self.right_reverse.step(rr_spike)

        #calculate signed wheel activations
        left_activation = lf_activation - lr_activation
        right_activation = rf_activation - rr_activation

        #convert signed activations into wheel velocities
        left_velocity = self.max_velocity * left_activation
        right_velocity = self.max_velocity * right_activation

        #enforce wheel velocity limits
        left_velocity = max(
            -self.max_velocity,
            min(self.max_velocity, left_velocity)
        )

        right_velocity = max(
            -self.max_velocity,
            min(self.max_velocity, right_velocity)
        )

        #store intermediate measurements for analysis
        diagnostics = {
            "lf_rate": lf_rate,
            "lr_rate": lr_rate,
            "rf_rate": rf_rate,
            "rr_rate": rr_rate,
            "lf_activation": lf_activation,
            "lr_activation": lr_activation,
            "rf_activation": rf_activation,
            "rr_activation": rr_activation,
            "left_activation": left_activation,
            "right_activation": right_activation
        }

        return left_velocity, right_velocity, diagnostics

    def reset(self):
        """resets all four motor decoders to remove previously accumulated spike activity"""

        #clear the spike history of every motor decoder
        self.left_forward.reset()
        self.left_reverse.reset()
        self.right_forward.reset()
        self.right_reverse.reset()
