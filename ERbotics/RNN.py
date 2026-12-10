from MLP import MLP, activation


class RNN(MLP):
    recurrent = True

    #feedback from the previous hidden state can retain information across timesteps
    def step(self, inputs):
        #all recurrent connections use the previous hidden state
        self.hidden = activation(self.W_in @ self._input(inputs) + self.W_rec @ self.hidden + self.b_hidden, self.hidden_activation)
        return self._output()
