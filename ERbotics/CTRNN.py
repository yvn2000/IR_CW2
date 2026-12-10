import numpy as np
from RNN import RNN
from MLP import activation


class CTRNN(RNN):
    continuous = True

    def __init__(self, *args, dt=0.032, tau_min=0.064, tau_max=2., tau_mapping='log', **kwargs):
        if not 0 < dt <= tau_min <= tau_max or tau_mapping not in ('log', 'linear'):
            raise ValueError('invalid integration or time constant configuration')
        self.dt, self.tau_min, self.tau_max = dt, tau_min, tau_max
        self.tau_mapping = tau_mapping
        super().__init__(*args, **kwargs)

    #map bounded genes to positive time constants that control how quickly neural states change
    def decode_tau(self, genes):
        u = (genes+1)/2
        if self.tau_mapping == 'log':
            self.tau = self.tau_min*(self.tau_max/self.tau_min)**u
        else:
            self.tau = self.tau_min + u*(self.tau_max-self.tau_min)

    def reset(self):
        self.state = np.zeros(self.n_hidden)
        self.hidden = activation(self.state + self.b_hidden, self.hidden_activation)

    #the leaky state integrates input and recurrent feedback over simulated time
    def step(self, inputs):
        #integrate all states simultaneously using forward euler
        drive = self.W_in @ self._input(inputs) + self.W_rec @ self.hidden
        self.state += self.dt/self.tau*(-self.state + drive)
        self.hidden = activation(self.state + self.b_hidden, self.hidden_activation)
        return self._output()
