
import numpy as np
from MLP import MLP, activation


class DeepMLP(MLP):
    """feedforward neural network containing two hidden layers"""

    def __init__(self, n_hidden2=3, **kwargs):
        """initializes the second hidden layer and inherited network parameters"""

        self.n_hidden2 = n_hidden2

        super().__init__(**kwargs)

    @property
    def genome_size(self):
        """calculates the total number of weights and biases in the network"""

        i, h, k, o = (
            self.n_inputs,
            self.n_hidden,
            self.n_hidden2,
            self.n_outputs
        )

        #include the weights and biases connecting each consecutive layer
        return i * h + h + h * k + k + k * o + o

    def set_genome(self, genome):
        """decodes a genome into the weights and biases of all network layers"""

        g = np.asarray(genome, dtype=float)

        #reject genomes with incorrect dimensions or invalid gene values
        if (
            g.shape != (self.genome_size,)
            or not np.isfinite(g).all()
            or np.any(abs(g) > 1)
        ):
            raise ValueError('invalid genome')

        self.genome = g.copy()

        pos = 0

        def take(shape, scale):
            """extracts and scales the next group of genes"""

            nonlocal pos

            #calculate the number of genes required for the requested parameter shape
            n = int(np.prod(shape))

            v = g[pos:pos + n].reshape(shape) * scale

            #advance the position so the next extraction uses the remaining genes
            pos += n

            return v

        h, k = self.n_hidden, self.n_hidden2

        #decode the connections between the input and first hidden layer
        self.W_in = take((h, self.n_inputs), self.weight_scale)
        self.b_hidden = take((h,), self.bias_scale)

        #decode the connections between the first and second hidden layers
        self.W_second = take((k, h), self.weight_scale)
        self.b_second = take((k,), self.bias_scale)

        #decode the connections between the second hidden layer and output layer
        self.W_out = take((self.n_outputs, k), self.weight_scale)
        self.b_out = take((self.n_outputs,), self.bias_scale)

        self.reset()

    def reset(self):
        """clears the stored activations of both hidden layers"""

        self.hidden = np.zeros(self.n_hidden + self.n_hidden2)

    #a second hidden layer allows additional nonlinear transformations of current sensor readings
    def step(self, inputs):
        """propagates the current sensory inputs through both hidden layers"""

        #calculate the activations of the first hidden layer
        a = activation(
            self.W_in @ self._input(inputs) + self.b_hidden,
            self.hidden_activation
        )

        #use the first hidden layer activations as inputs to the second hidden layer
        b = activation(
            self.W_second @ a + self.b_second,
            self.hidden_activation
        )

        #store both hidden layer activations together for diagnostic recording
        self.hidden = np.concatenate((a, b))

        #calculate the output using the second hidden layer activations
        o = activation(
            self.W_out @ b + self.b_out,
            self.output_activation
        )

        #rescale sigmoid outputs from [0, 1] to [-1, 1]
        return 2 * o - 1 if self.output_activation == 'sigmoid' else o
