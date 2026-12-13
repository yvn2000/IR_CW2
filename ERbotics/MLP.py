
import numpy as np


def activation(x, kind):
    """applies the requested activation function to the supplied values"""

    if kind == 'tanh':
        return np.tanh(x)

    if kind == 'sigmoid':
        #clip the input to prevent numerical overflow during exponentiation
        return 1 / (1 + np.exp(-np.clip(x, -700, 700)))

    if kind == 'hard_tanh':
        return np.clip(x, -1, 1)

    raise ValueError(f'unknown activation: {kind}')


class MLP:
    """feedforward neural network and base implementation for recurrent architectures"""

    recurrent = False
    continuous = False

    def __init__(
        self,
        n_inputs=11,
        n_hidden=5,
        n_outputs=2,
        weight_scale=3.,
        bias_scale=2.,
        recurrent_scale=3.,
        hidden_activation='tanh',
        output_activation='tanh'
    ):
        """initializes the network architecture, parameter scales and activation functions"""

        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs

        self.weight_scale = weight_scale
        self.bias_scale = bias_scale
        self.recurrent_scale = recurrent_scale

        self.hidden_activation = hidden_activation
        self.output_activation = output_activation

        #initialize all network parameters using a zero-valued genome
        self.set_genome(np.zeros(self.genome_size))

    @property
    def genome_size(self):
        """calculates the number of genes required by the network architecture"""

        i, h, o = (
            self.n_inputs,
            self.n_hidden,
            self.n_outputs
        )

        #include recurrent weights and time constants only for architectures that require them
        return (
            i * h
            + h
            + h * o
            + o
            + self.recurrent * h * h
            + self.continuous * h
        )

    #decode a bounded real valued genome into weights and biases with fixed scaling
    def set_genome(self, genome):
        """converts a genome into the network parameters required by the architecture"""

        g = np.asarray(genome, dtype=float)

        #validate the genome dimensions, numerical values and permitted gene range
        if (
            g.shape != (self.genome_size,)
            or not np.all(np.isfinite(g))
            or np.any(np.abs(g) > 1)
        ):
            raise ValueError('invalid genome length, bounds or values')

        self.genome = g.copy()

        p = 0

        def take(shape, scale=1.):
            """extracts, reshapes and scales the next group of genes"""

            nonlocal p

            #calculate how many genes are required for the requested parameter shape
            n = int(np.prod(shape))

            result = g[p:p + n].reshape(shape).copy() * scale

            #advance the position so subsequent extractions use the remaining genes
            p += n

            return result

        h, i, o = (
            self.n_hidden,
            self.n_inputs,
            self.n_outputs
        )

        #decode genes in row-major order
        self.W_in = take((h, i), self.weight_scale)
        self.b_hidden = take((h,), self.bias_scale)

        #recurrent architectures require additional connections between hidden neurons
        if self.recurrent:
            self.W_rec = take((h, h), self.recurrent_scale)

        self.W_out = take((o, h), self.weight_scale)
        self.b_out = take((o,), self.bias_scale)

        #continuous architectures also require a time constant for each hidden neuron
        if self.continuous:
            self.decode_tau(take((h,)))

        self.reset()

    #clear diagnostic activations between trials
    def reset(self):
        """resets the stored hidden neuron activations"""

        self.hidden = np.zeros(self.n_hidden)

    def _input(self, inputs):
        """converts and validates the sensory input vector"""

        x = np.asarray(inputs, dtype=float)

        if (
            x.shape != (self.n_inputs,)
            or not np.all(np.isfinite(x))
        ):
            raise ValueError('invalid sensor input')

        return x

    def _output(self):
        """calculates the network output from the current hidden activations"""

        o = activation(
            self.W_out @ self.hidden + self.b_out,
            self.output_activation
        )

        #remap sigmoid motor outputs to signed values
        return 2 * o - 1 if self.output_activation == 'sigmoid' else o

    #feedforward tanh layers recompute activations from current inputs without recurrent memory
    def step(self, inputs):
        """performs a forward pass using the current sensory inputs"""

        self.hidden = activation(
            self.W_in @ self._input(inputs) + self.b_hidden,
            self.hidden_activation
        )

        return self._output()

    #lab 4 compatible forward interface retaining the original network calculation
    def propagate_forward(self, data):
        """provides the original lab interface for forward propagation"""

        return self.step(data)
