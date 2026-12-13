
import numpy as np

from LIF_neuron import LIFNeuron


class SpikingNeuralNetwork:

    """
    LIF:
    V(t) = V(t-1) + ( deltaT / TAU ) * ( -V(t-1) + R*I(t) ) 
            
    V(t)   -> current voltage
    deltaT -> length of the small time step used in the simulation
    TAU    -> membrane time constant, which determines how fast the voltage decays back to rest
    R      -> membrane resistance
    I      -> input electrical current
    """

    def __init__(self, neurons, weights):
        """initializes the network neurons, synaptic connections and spike state"""

        #store network neurons
        self.neurons = list(neurons)

        #determine number of neurons
        self.num_neurons = len(self.neurons)

        #validate number of neurons
        if self.num_neurons == 0:
            raise ValueError(
                "Network must contain at least one neuron"
            )

        #store synaptic weight matrix
        self.weights = np.array(
            weights,
            dtype=float,
            copy=True
        )

        #validate weight matrix dimensions
        if self.weights.shape != (
            self.num_neurons,
            self.num_neurons
        ):
            raise ValueError(
                "Weight matrix must have shape (N, N)"
            )

        #initialise previous spike vector
        self.previous_spikes = np.zeros(
            self.num_neurons,
            dtype=int
        )

        #initialise network state
        self.reset()

    def step(self, external_currents, dt, transmission_mask=None):
        """advances the network by one timestep and returns spikes and membrane potentials"""

        #convert external currents into numpy array
        external_currents = np.asarray(
            external_currents,
            dtype=float
        )

        #validate external current dimensions
        if external_currents.shape != (
            self.num_neurons,
        ):
            raise ValueError(
                "External currents must have shape (N,)"
            )

        #copy previous spikes
        transmitted_spikes = self.previous_spikes.copy()

        #apply optional transmission mask
        if transmission_mask is not None:

            transmission_mask = np.asarray(
                transmission_mask
            )

            if transmission_mask.shape != transmitted_spikes.shape:
                raise ValueError(
                    "Transmission mask shape must match spike vector"
                )

            #modify spike transmission without changing the stored previous spike vector
            transmitted_spikes = (
                transmitted_spikes * transmission_mask
            )

        #calculate synaptic currents
        #each neuron receives weighted contributions from spikes produced during the previous timestep
        synaptic_currents = self.weights @ transmitted_spikes

        #combine external and synaptic currents
        total_currents = (
            external_currents + synaptic_currents
        )

        #initialise current spike vector
        current_spikes = np.zeros(
            self.num_neurons,
            dtype=int
        )

        #initialise membrane potential vector
        membrane_potentials = np.zeros(
            self.num_neurons,
            dtype=float
        )

        #update all neurons synchronously
        #all input currents are calculated before updating any individual neuron
        for i, neuron in enumerate(self.neurons):

            spike, potential = neuron.step(
                total_currents[i],
                dt
            )

            current_spikes[i] = spike
            membrane_potentials[i] = potential

        #store spikes for the next timestep
        self.previous_spikes = current_spikes.copy()

        #return network outputs
        return current_spikes, membrane_potentials

    def reset(self):
        """clears individual neuron states and stored network spikes"""

        #reset all individual neurons
        for neuron in self.neurons:
            neuron.reset()

        #clear previous network spikes
        self.previous_spikes = np.zeros(
            self.num_neurons,
            dtype=int
        )
