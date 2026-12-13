import numpy as np
from LIF_neuron import LIFNeuron
from DeterministicRateEncoder import DeterministicRateEncoder
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


#closed-loop neural controller for a single-junction t-maze
#all behavioural decisions emerge from neural spikes and fixed synaptic weights
#no external marker flag, position input or turn-duration counter is used
class NeuroboticsSNN:
    """
    LIF:
    V(t) = V(t-1) + ( deltaT / TAU ) * ( -V(t-1) + R*I(t) ) 
            
    V(t)   -> current voltage
    deltaT -> length of the small time step used in the simulation
    TAU    -> membrane time constant, which determines how fast the voltage decays back to rest
    R      -> membrane resistance
    I      -> input electrical current
    """

    #neuron terminology

    #locomotion and obstacle avoidance
    #DRIVE - tonic neuron that maintains forward locomotion
    #AVOID_L - responds to right-side obstacles and steers the robot left
    #AVOID_R - responds to left-side obstacles and steers the robot right

    #marker detection and memory
    #MARKER - detects the black marker using encoded ground sensor readings
    #M1 - first memory neuron that receives excitation from the marker neuron
    #M2 - recurrent memory neuron that helps maintain the detected cue
    #M3 - recurrent memory neuron that helps maintain the detected cue
    #M1, M2 and M3 retain the cue through persistent recurrent spiking

    #junction detection and direction selection
    #JUNCTION - detects the t-maze junction using frontal and lateral proximity sensors
    #SELECT_L - selects the left turn when the junction is detected without active memory
    #SELECT_R - selects the right turn when the junction is detected with active memory

    #turn execution
    #TURN_L - maintains neural activity responsible for executing a left turn
    #TURN_R - maintains neural activity responsible for executing a right turn

    #neural timing and termination
    #TIMER_L - integrates left-turn spikes until its firing threshold is reached
    #TIMER_R - integrates right-turn spikes until its firing threshold is reached
    #RESET_L - inhibits the left-turn neuron to terminate its recurrent activity
    #RESET_R - inhibits the right-turn neuron to terminate its recurrent activity
    #TURN_DONE - recurrent neuron that inhibits further direction selection after turn termination

    #motor neurons
    #LF - left wheel forward activation
    #LR - left wheel reverse activation
    #RF - right wheel forward activation
    #RR - right wheel reverse activation

    #sensory inputs
    #PS0-PS7 - encoded readings from the eight proximity sensors
    #GROUND - encoded average of the three normalized ground sensor readings

    #lf/lr and rf/rr represent forward/reverse activity for each wheel (left or right)
    #m1 to m3 retain the marker cue and turn_done prevents repeated junction turns
    names = ('DRIVE', 'AVOID_L', 'AVOID_R', 'MARKER', 'M1', 'M2', 'M3',
             'JUNCTION', 'SELECT_L', 'SELECT_R', 'TURN_L', 'TURN_R',
             'TIMER_L', 'TIMER_R', 'RESET_L', 'RESET_R', 'LF', 'LR', 'RF', 'RR', 'TURN_DONE')
    sensory_names = tuple(f'PS{i}' for i in range(8)) + ('GROUND',)

    def __init__(self):
        """initializes the neural network, sensory encoders, synaptic connections and motor decoder"""

        #one neural update per webots timestep, measured in seconds
        self.dt = .032
        #map readable neuron names to numerical matrix indices
        self.index = {name: i for i, name in enumerate(self.names)}
        self.sensory_index = {name: i for i, name in enumerate(self.sensory_names)}

        #w[destination, source] stores the internal synaptic weight
        #w_sensory has one column per sensory encoder
        #zero means no connection, positive means excitation, negative means inhibition
        self.W = np.zeros((21, 21))
        self.W_sensory = np.zeros((21, 9))

        #only drive receives constant external current to sustain forward motion
        self.external_current = np.zeros(21)
        self.external_current[self.index['DRIVE']] = 3.25
        self._build_connections()

        #lif equation: tau * dv/dt = -v + r*i
        #euler update: v_new = v + dt/tau * (-v + r*i)
        #a threshold crossing emits a spike and resets the membrane potential
        #timer neurons integrate more slowly than the other neurons
        self.neurons = []
        for name in self.names:
            tau = .3 if name.startswith('TIMER_') else .1
            self.neurons.append(LIFNeuron(tau=tau, resistance=1.,
                                          threshold=1., reset_potential=0.))
            
        #deterministic rate encoding: target frequency = normalized input * 25 hz
        #the encoder accumulates fractional spike phase across timesteps
        self.encoders = [DeterministicRateEncoder(max_frequency=25., dt=self.dt)
                         for _ in self.sensory_names]
        
        #six samples retain 6 * 0.032 = 0.192 seconds of motor spike history
        #maximum discrete firing rate = 1 / dt = 31.25 hz
        #an even window avoids alternating counts for regular half-rate motor firing

        self.decoder = BidirectionalMotorDecoder(window_steps=6, dt=self.dt, reference_frequency=31.25, max_velocity=6.28)
        self.reset()

    #store a connection from an internal neuron to another internal neuron
    def _connect(self, source, destination, weight):
        """stores a weighted connection between two internal neurons"""

        self.W[self.index[destination], self.index[source]] = weight

    #store a connection from a sensory encoder to an internal neuron
    def _sensory_connect(self, source, destination, weight):
        """stores a weighted connection from a sensory encoder to an internal neuron"""

        self.W_sensory[self.index[destination], self.sensory_index[source]] = weight

    def _build_connections(self):
        """constructs the fixed synaptic connections for locomotion, memory, selection and turning"""

        #tonic locomotion and avoidance
        #drive excites both forward motor neurons to move straight ahead
        for motor in ('LF', 'RF'):
            self._connect('DRIVE', motor, 2.)

        #right-facing sensors excite left avoidance and vice versa
        #slowing the inner wheel steers the robot away from the detected obstacle
        for direction, sensors, motor in [('L', (0, 1, 2), 'LF'), ('R', (5, 6, 7), 'RF')]:
            for sensor in sensors:
                self._sensory_connect(f'PS{sensor}', f'AVOID_{direction}', 2.25)
            #weaker inhibition reduces excessive corrective steering
            self._connect(f'AVOID_{direction}', motor, -.375)

        #mutual inhibition reduces competition between opposing corrections
        self._connect('AVOID_L', 'AVOID_R', -1.)
        self._connect('AVOID_R', 'AVOID_L', -1.)

        #marker detection and recurrent memory
        self._sensory_connect('GROUND', 'MARKER', 2.25)
        #one isolated marker spike is insufficient to activate resting m1
        #closely spaced spikes can accumulate enough potential to cross threshold
        self._connect('MARKER', 'M1', 2.5)

        #three mutually excitatory neurons sustain the cue after the marker disappears
        #there are no self-connections within this memory population
        memory = ('M1', 'M2', 'M3')
        for source in memory:
            for destination in memory:
                if source != destination:
                    self._connect(source, destination, 3.25)
            #active memory suppresses left selection and primes right selection
            self._connect(source, 'SELECT_L', -1.25)
            self._connect(source, 'SELECT_R', .25)

        #junction detection and directional selection
        #front obstacle activity excites junction detection
        for sensor in ('PS0', 'PS7'):
            self._sensory_connect(sensor, 'JUNCTION', 2.5)

        #lateral wall activity suppresses detection while inside the stem
        for sensor in ('PS2', 'PS5'):
            self._sensory_connect(sensor, 'JUNCTION', -4.)

        #without memory the junction preferentially activates left selection
        #with memory the right neuron is primed and the left neuron is inhibited
        self._connect('JUNCTION', 'SELECT_L', 3.25)
        self._connect('JUNCTION', 'SELECT_R', 1.)

        #turn execution and neural termination
        #construct mirrored left and right turning circuits
        for side, opposite, forward, reverse in [('L', 'R', 'LF', 'LR'), ('R', 'L', 'RF', 'RR')]:
            turn, timer, reset = f'TURN_{side}', f'TIMER_{side}', f'RESET_{side}'
            self._connect(f'SELECT_{side}', turn, 3.25)

            #self-excitation sustains the selected turn after the selection spike
            self._connect(turn, turn, 3.25)
            self._connect(turn, f'TURN_{opposite}', -2.)

            #inhibit forward and excite reverse on the inner wheel for rotation
            self._connect(turn, forward, -1.25)
            self._connect(turn, reverse, 2.5)

            #timer integrates repeated turn spikes until its threshold is reached
            #for constant input w, v[n] = w * (1 - (1 - dt/tau)**n) from rest
            #the calibrated weight targets 21 integration steps before a timer spike
            #synaptic delays bring the observed turn-to-reset interval to 736 ms
            #this is neural timing, not feedback from measured robot orientation
            self._connect(turn, timer, 1.1099178968450036)
            self._connect(timer, reset, 3.25)

            #reset inhibition interrupts the recurrent turn activity
            self._connect(reset, turn, -.5)

            #coordination suppresses avoidance during rotation to protect turn calibration
            #this temporarily removes the normal avoidance response
            #selection is also suppressed to prevent retriggering during the turn
            #neural coordination connections
            for target in ('AVOID_L', 'AVOID_R'):
                self._connect(turn, target, -6.)

            for target in ('SELECT_L', 'SELECT_R'):
                self._connect(turn, target, -3.5)

            #reset activates a persistent completion neuron, not a physical success sensor
            self._connect(reset, 'TURN_DONE', 3.25)

        #persistent completion activity blocks further selections until trial reset
        self._connect('TURN_DONE', 'TURN_DONE', 3.25)

        for target in ('SELECT_L', 'SELECT_R'):
            self._connect('TURN_DONE', target, -3.5)

    def reset(self):
        """clears neural, encoder and decoder states between trials"""

        #initialize neural and decoder state between independent trials
        for neuron in self.neurons:
            neuron.reset()

        for encoder in self.encoders:
            encoder.reset()

        self.decoder.reset()
        self.previous_spikes = np.zeros(21, dtype=int)
        self.previous_sensory_spikes = np.zeros(9, dtype=int)

    @staticmethod
    #convert raw sensor readings to nine bounded neural input values
    def normalize(proximity_raw, ground_raw):
        """converts raw proximity and ground readings into nine bounded sensory inputs"""

        proximity = np.asarray(proximity_raw, dtype=float)
        ground = np.asarray(ground_raw, dtype=float)

        if proximity.shape != (8,) or ground.shape != (3,):
            raise ValueError('expected eight proximity and three ground readings')
        
        if not np.isfinite(proximity).all() or not np.isfinite(ground).all():
            raise ValueError('sensor readings must be finite')
        
        #proximity = clip((raw - minimum) / (maximum - minimum), 0, 1)
        proximity = np.clip((proximity - 67.19) / (800. - 67.19), 0., 1.)

        #ground = mean(clip((white - raw) / (white - black), 0, 1))
        #white maps to zero and black maps to one
        #clip each ground sensor before averaging, rather than clipping the average
        ground = np.clip((846. - ground) / 546., 0., 1.).mean()
        return np.append(proximity, ground)

    #advance the complete network by one timestep and return wheel commands
    def step(self, proximity_raw, ground_raw):
        """advances the network by one timestep and returns wheel commands and neural diagnostics"""

        normalized = self.normalize(proximity_raw, ground_raw)
        #encode each normalized sensor value as a binary spike
        sensory_spikes = np.array([encoder.step(value)[0]
                                   for encoder, value in zip(self.encoders, normalized)], dtype=int)
        
        #current = w @ previous_internal_spikes + w_sensory @ previous_sensory_spikes + bias
        #all neurons read the same previous snapshot, giving each synapse a one-step delay
        #all synapses use the previous timestep snapshot
        current = (self.W @ self.previous_spikes
                   + self.W_sensory @ self.previous_sensory_spikes
                   + self.external_current)
        
        #update each lif neuron using its summed current
        #the neuron returns a binary spike and the potential before any spike reset
        results = [neuron.step(float(value), self.dt)
                   for neuron, value in zip(self.neurons, current)]
        
        spikes = np.array([s for s, v in results], dtype=int)
        potentials = np.array([v for s, v in results], dtype=float)

        #commit new spike vectors only after all neurons have been updated
        self.previous_spikes = spikes.copy()
        self.previous_sensory_spikes = sensory_spikes.copy()

        #wheel velocity = max_velocity * (forward_activation - reverse_activation)
        #decode current motor spikes without an additional synaptic delay
        lf = int(spikes[self.index['LF']])
        lr = int(spikes[self.index['LR']])
        rf = int(spikes[self.index['RF']])
        rr = int(spikes[self.index['RR']])

        left, right, motor = self.decoder.step(lf, lr, rf, rr)

        #expose neural activity for logging and evaluation, not behavioural control
        diagnostics = {'normalized': dict(zip(self.sensory_names, normalized)),
                       'sensory_spikes': dict(zip(self.sensory_names, sensory_spikes)),
                       'spikes': dict(zip(self.names, spikes)),
                       'potentials': dict(zip(self.names, potentials)),
                       'currents': dict(zip(self.names, current)),
                       'motor': motor}
        
        return float(left), float(right), diagnostics
