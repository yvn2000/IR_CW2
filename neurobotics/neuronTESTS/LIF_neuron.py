
class LIFNeuron:
    """implements a leaky integrate-and-fire neuron with threshold-based spiking and membrane potential reset"""

    def __init__(
        self,
        tau=0.1,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    ):
        """initializes the neuron parameters and internal state"""

        #initialise neuron parameters
        self.tau = tau
        self.resistance = resistance
        self.threshold = threshold
        self.reset_potential = reset_potential

        #initialise neuron state
        self.membrane_potential = reset_potential
        self.spike = 0

    def step(self, input_current, dt):
        """updates the membrane potential for one timestep and returns the spike and potential before reset"""

        #calculate the change in membrane potential
        '''
        deltaV = ( deltaT / TAU ) * ( -V + RI ) 
        
        deltaV -> change in voltage (or membrane potential)
        V      -> current voltage
        deltaT -> length of the small time step used in the simulation
        TAU    -> membrane time constant, which determines how fast the voltage decays back to rest
        R      -> membrane resistance
        I      -> input electrical current
        '''
        delta_v = (dt / self.tau) * (
            -self.membrane_potential
            + self.resistance * input_current
        )

        #update membrane potential
        #newV = oldV + deltaV
        self.membrane_potential = self.membrane_potential + delta_v

        #store potential before checking the threshold
        potential_before_reset = self.membrane_potential

        #check whether the neuron fires
        if self.membrane_potential >= self.threshold:
            self.spike = 1
            self.membrane_potential = self.reset_potential
        else:
            self.spike = 0

        #return spike and potential before reset
        return self.spike, potential_before_reset

    def reset(self):
        """restores the membrane potential and spike state to their initial values"""

        #reset internal neuron state
        self.membrane_potential = self.reset_potential
        self.spike = 0
