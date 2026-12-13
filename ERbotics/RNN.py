
from MLP import MLP, activation


class RNN(MLP):
    """recurrent neural network with feedback connections between hidden neurons"""

    recurrent = True

    #feedback from the previous hidden state can retain information across timesteps
    def step(self, inputs):
        """updates the hidden state using current inputs and previous hidden activations"""

        #all recurrent connections use the previous hidden state
        self.hidden = activation(
            self.W_in @ self._input(inputs)
            + self.W_rec @ self.hidden
            + self.b_hidden,
            self.hidden_activation
        )

        #calculate the motor outputs using the updated hidden activations
        return self._output()
