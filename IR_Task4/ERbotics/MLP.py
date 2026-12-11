import numpy as np


def activation(x, kind):
    if kind == 'tanh':
        return np.tanh(x)
    if kind == 'sigmoid':
        return 1 / (1 + np.exp(-np.clip(x, -700, 700)))
    if kind == 'hard_tanh':
        return np.clip(x, -1, 1)
    raise ValueError(f'unknown activation: {kind}')


class MLP:
    recurrent = False
    continuous = False

    def __init__(self, n_inputs=11, n_hidden=5, n_outputs=2,
                 weight_scale=3., bias_scale=2., recurrent_scale=3.,
                 hidden_activation='tanh', output_activation='tanh'):
        self.n_inputs, self.n_hidden, self.n_outputs = n_inputs, n_hidden, n_outputs
        self.weight_scale, self.bias_scale = weight_scale, bias_scale
        self.recurrent_scale = recurrent_scale
        self.hidden_activation, self.output_activation = hidden_activation, output_activation
        self.set_genome(np.zeros(self.genome_size))

    @property
    def genome_size(self):
        i, h, o = self.n_inputs, self.n_hidden, self.n_outputs
        return i*h + h + h*o + o + self.recurrent*h*h + self.continuous*h

    #decode a bounded real valued genome into weights and biases with fixed scaling
    def set_genome(self, genome):
        g = np.asarray(genome, dtype=float)
        if g.shape != (self.genome_size,) or not np.all(np.isfinite(g)) or np.any(np.abs(g) > 1):
            raise ValueError('invalid genome length, bounds or values')
        self.genome = g.copy()
        p = 0
        def take(shape, scale=1.):
            nonlocal p
            n = int(np.prod(shape))
            result = g[p:p+n].reshape(shape).copy()*scale
            p += n
            return result
        h, i, o = self.n_hidden, self.n_inputs, self.n_outputs
        #decode genes in row-major order
        self.W_in = take((h,i), self.weight_scale)
        self.b_hidden = take((h,), self.bias_scale)
        if self.recurrent:
            self.W_rec = take((h,h), self.recurrent_scale)
        self.W_out = take((o,h), self.weight_scale)
        self.b_out = take((o,), self.bias_scale)
        if self.continuous:
            self.decode_tau(take((h,)))
        self.reset()

    #clear diagnostic activations between trials
    def reset(self):
        self.hidden = np.zeros(self.n_hidden)

    def _input(self, inputs):
        x = np.asarray(inputs, dtype=float)
        if x.shape != (self.n_inputs,) or not np.all(np.isfinite(x)):
            raise ValueError('invalid sensor input')
        return x

    def _output(self):
        o = activation(self.W_out @ self.hidden + self.b_out, self.output_activation)
        #remap sigmoid motor outputs to signed values
        return 2*o-1 if self.output_activation == 'sigmoid' else o

    #feedforward tanh layers recompute activations from current inputs without recurrent memory
    def step(self, inputs):
        self.hidden = activation(self.W_in @ self._input(inputs) + self.b_hidden, self.hidden_activation)
        return self._output()

    #lab 4 compatible forward interface retaining the original network calculation
    def propagate_forward(self, data):
        return self.step(data)
