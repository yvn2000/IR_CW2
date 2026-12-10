import numpy as np
from MLP import MLP, activation

class DeepMLP(MLP):
    def __init__(self,n_hidden2=3,**kwargs):
        self.n_hidden2=n_hidden2
        super().__init__(**kwargs)
    @property
    def genome_size(self):
        i,h,k,o=self.n_inputs,self.n_hidden,self.n_hidden2,self.n_outputs
        return i*h+h+h*k+k+k*o+o
    def set_genome(self,genome):
        g=np.asarray(genome,dtype=float)
        if g.shape!=(self.genome_size,) or not np.isfinite(g).all() or np.any(abs(g)>1): raise ValueError('invalid genome')
        self.genome=g.copy(); pos=0
        def take(shape,scale):
            nonlocal pos
            n=int(np.prod(shape)); v=g[pos:pos+n].reshape(shape)*scale; pos+=n; return v
        h,k=self.n_hidden,self.n_hidden2
        self.W_in=take((h,self.n_inputs),self.weight_scale); self.b_hidden=take((h,),self.bias_scale)
        self.W_second=take((k,h),self.weight_scale); self.b_second=take((k,),self.bias_scale)
        self.W_out=take((self.n_outputs,k),self.weight_scale); self.b_out=take((self.n_outputs,),self.bias_scale)
        self.reset()
    def reset(self):
        self.hidden=np.zeros(self.n_hidden+self.n_hidden2)
    #a second hidden layer allows additional nonlinear transformations of current sensor readings
    def step(self,inputs):
        a=activation(self.W_in@self._input(inputs)+self.b_hidden,self.hidden_activation)
        b=activation(self.W_second@a+self.b_second,self.hidden_activation)
        self.hidden=np.concatenate((a,b))
        o=activation(self.W_out@b+self.b_out,self.output_activation)
        return 2*o-1 if self.output_activation=='sigmoid' else o
