
import numpy as np
from RNN import RNN
from MLP import activation


class CTRNN(RNN):
    """continuous-time recurrent neural network using forward euler integration"""

    continuous = True

    def __init__(
        self,
        *args,
        dt=0.032,
        tau_min=0.064,
        tau_max=2.,
        tau_mapping='log',
        **kwargs
    ):
        """initializes the integration timestep and time constant configuration"""

        #validate the integration timestep and supported time constant mappings
        if (
            not 0 < dt <= tau_min <= tau_max
            or tau_mapping not in ('log', 'linear')
        ):
            raise ValueError('invalid integration or time constant configuration')

        self.dt = dt
        self.tau_min = tau_min
        self.tau_max = tau_max

        self.tau_mapping = tau_mapping

        #initialize the inherited recurrent network parameters
        super().__init__(*args, **kwargs)

    #map bounded genes to positive time constants that control how quickly neural states change
    def decode_tau(self, genes):
        """converts normalized genome values into neural time constants"""

        #convert genes from the interval [-1, 1] to [0, 1]
        u = (genes + 1) / 2

        if self.tau_mapping == 'log':
            self.tau = self.tau_min * (self.tau_max / self.tau_min) ** u

        else:
            self.tau = self.tau_min + u * (self.tau_max - self.tau_min)

    def reset(self):
        """resets the internal neural states before a new trial"""

        self.state = np.zeros(self.n_hidden)

        #calculate the initial hidden activity using the hidden biases
        self.hidden = activation(
            self.state + self.b_hidden,
            self.hidden_activation
        )

    #the leaky state integrates input and recurrent feedback over simulated time
    def step(self, inputs):
        """advances the continuous neural dynamics by one simulation timestep"""

        #integrate all states simultaneously using forward euler
        drive = self.W_in @ self._input(inputs) + self.W_rec @ self.hidden

        self.state += self.dt / self.tau * (-self.state + drive)

        #convert the updated internal states into hidden neuron activations
        self.hidden = activation(
            self.state + self.b_hidden,
            self.hidden_activation
        )

        return self._output()
