from controller import Supervisor
from controller import Keyboard
from controller import Display

import numpy as np
import ga,os,sys,struct
import csv, random, time  # csv: write the logs; random: seed the GA; time: wall-clock cost of a run
# ----- Settings used by the seeding, logging and reward code below -----
BASE_SEED = 1  # evolution run k (k = 0, 1, 2, ...) is seeded with BASE_SEED + k so every run can be reproduced
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this controller; every file is read and written relative to it
RESULTS_DIR = os.path.join(HERE, "results")  # folder that receives the CSV logs and the saved genotypes
BEST_FILE = "Best.npy"  # genotype file written by the GA and read by the R key (keep this exact capitalisation, Linux is case sensitive)
START_XZ = np.array([0.007, 0.35])  # start position of the robot on the ground plane (x, z)
REWARD_ZONE = {"left": np.array([-0.37, -0.16]),  # measured centre (x, z) of the left reward zone, used to shape the reward
               "right": np.array([0.37, -0.16])}  # measured centre (x, z) of the right reward zone
ZONE_X = 0.36  # the end of an arm is reached when |x| >= 0.36, the same success region as the shared Task 4 evaluator
CORRIDOR_Z = (-0.212401, -0.107401)  # z limits of the arm corridor, the same region as the shared Task 4 evaluator

class SupervisorGA:
    def __init__(self):
        # Simulation Parameters
        # Please, do not change these parameters
        self.time_step = 32 # ms
        self.time_experiment = 60 # s
        
        # Initiate Supervisor Module
        self.supervisor = Supervisor()
        # Check if the robot node exists in the current world file
        self.robot_node = self.supervisor.getFromDef("Controller")
        if self.robot_node is None:
            sys.stderr.write("No DEF Controller node found in the current world file\n")
            sys.exit(1)
        # Get the robots translation and rotation current parameters    
        self.trans_field = self.robot_node.getField("translation")  
        self.rot_field = self.robot_node.getField("rotation")
        
        # Check Receiver and Emitter are enabled
        self.emitter = self.supervisor.getDevice("emitter")
        self.receiver = self.supervisor.getDevice("receiver")
        self.receiver.enable(self.time_step)
        
        # Initialize the receiver and emitter data to null
        self.receivedData = "" 
        self.receivedWeights = "" 
        self.receivedFitness = "" 
        self.emitterData = ""
        
        ###########
        ### DEFINE here the 3 GA Parameters:
        self.num_generations = 100  # number of generations of the evolution
        self.num_population = 30  # individuals per generation
        self.num_elite = 3  # the 3 best individuals are copied unchanged into the next generation
        
        # size of the genotype variable
        self.num_weights = 0
        
        # Creating the initial population
        self.population = []
        
        # All Genotypes
        self.genotypes = []
        
        # Display: screen to plot the fitness values of the best individual and the average of the entire population
        self.display = self.supervisor.getDevice("display")
        self.width = self.display.getWidth()
        self.height = self.display.getHeight()
        self.prev_best_fitness = 0.0;
        self.prev_average_fitness = 0.0;
        self.display.drawText("Fitness (Best - Red)", 0,0)
        self.display.drawText("Fitness (Average - Green)", 0,10)
        
        # Black mark
        self.mark_node = self.supervisor.getFromDef("Mark")
        if self.mark_node is None:
            sys.stderr.write("No DEF Mark node found in the current world file\n")
            sys.exit(1)
        self.mark_trans_field = self.mark_node.getField("translation")      
        self.run_index = 0  # counts the evolution runs started with S; it selects the seed of the next run
        self.interaction_loops = 1  # how many times each individual repeats the pair of trials (the first run used 3)

    def createRandomPopulation(self):
        # Wait until the supervisor receives the size of the genotypes (number of weights)
        if(self.num_weights > 0):
            #  Size of the population and genotype
            pop_size = (self.num_population,self.num_weights)
            # Create the initial population with random weights
            self.population = np.random.uniform(low=-1.0, high=1.0, size=pop_size)

    def handle_receiver(self):
        while(self.receiver.getQueueLength() > 0):
            #Webots 2022: 
            #self.receivedData = self.receiver.getData().decode("utf-8")
            #Webots 2023: 
            self.receivedData = self.receiver.getString()
            typeMessage = self.receivedData[0:7]
            # Check Message 
            if(typeMessage == "weights"):
                self.receivedWeights = self.receivedData[9:len(self.receivedData)] 
                self.num_weights = int(self.receivedWeights)
            elif(typeMessage == "fitness"):  
                self.receivedFitness = float(self.receivedData[9:len(self.receivedData)])
            self.receiver.nextPacket()
        
    def handle_emitter(self):
        if(self.num_weights > 0):
            # Send genotype of an individual
            string_message = str(self.emitterData)
            string_message = string_message.encode("utf-8")
            #print("Supervisor send:", string_message)
            self.emitter.send(string_message)     
        
    def run_seconds(self,seconds):
        #print("Run Simulation")
        stop = int((seconds*1000)/self.time_step)
        iterations = 0
        while self.supervisor.step(self.time_step) != -1:
            self.handle_emitter()
            self.handle_receiver()
            if(stop == iterations):
                break    
            iterations = iterations + 1
                
    def zone_side(self, x, z):  # tells which arm end (if any) a ground position lies in
        if CORRIDOR_Z[0] < z < CORRIDOR_Z[1] and abs(x) >= ZONE_X:  # inside the corridor and far enough along it
            return "right" if x > 0 else "left"  # the sign of x identifies the arm
        return None  # not at the end of either arm

    def trial_reward(self, correct):  # reward in [0, 1] for where the trial ended, "correct" is "left" or "right"
        x, _, z = self.trans_field.getSFVec3f()  # final position of the robot (the supervisor can read it)
        here = np.array([x, z])  # ground-plane position (x, z)
        side = self.zone_side(x, z)  # arm end reached, if any
        if side == correct:  # ended in the correct arm
            return 1.0  # full reward
        if side is not None:  # ended in the wrong arm
            return 0.0  # no reward
        d_ok = np.linalg.norm(here - REWARD_ZONE[correct])  # distance to the correct zone centre
        return 0.5 * max(0.0, 1.0 - d_ok / np.linalg.norm(START_XZ - REWARD_ZONE[correct]))  # partial reward that grows as the robot gets closer, at most 0.5
    def evaluate_genotype(self,genotype,generation):
        # Here you can choose how many times the current individual will interact with both environments
        # At each interaction loop, one trial on each environment will be performed
        numberofInteractionLoops = self.interaction_loops  # loop count now comes from one setting in __init__
        currentInteraction = 0
        fitnessPerTrial = []
        prev_cum = 0.0  # running mean reported after the previous trial of this individual
        while currentInteraction < numberofInteractionLoops:
            #######################################
            # TRIAL: TURN RIGHT
            #######################################
            # Send genotype to robot for evaluation
            self.emitterData = str(genotype)
            
            # Reset robot position and physics
            INITIAL_TRANS = [0.007, 0, 0.35]
            self.trans_field.setSFVec3f(INITIAL_TRANS)
            INITIAL_ROT = [-0.5, 0.5, 0.5, 2.09]
            self.rot_field.setSFRotation(INITIAL_ROT)
            self.robot_node.resetPhysics()
            
            # Reset the black mark position and physics
            #Webots 2022:  
            # INITIAL_TRANS = [0.01, -0.03425, 0.193]
            #Webots 2023:
            INITIAL_TRANS = [0.01, -0.0249, 0.193]
            self.mark_trans_field.setSFVec3f(INITIAL_TRANS)
            self.mark_node.resetPhysics()
        
            # Evaluation genotype 
            self.run_seconds(self.time_experiment)
        
            # Measure fitness
            fitness = self.receivedFitness
            
            # Check for Reward and add it to the fitness value here
            # Add your code here
            k = len(fitnessPerTrial) + 1  # number of this trial among the trials of this individual
            phi = k * self.receivedFitness - (k - 1) * prev_cum  # the controller reports a running mean over all trials of the same genotype, so this recovers the movement fitness of this trial alone
            prev_cum = self.receivedFitness  # keep the running mean for the next trial
            fitness = 0.5 * phi + 0.5 * self.trial_reward("right")  # half movement fitness, half reward for ending in the right arm
            
            print("Fitness: {}".format(fitness))     
                        
            # Add fitness value to the vector
            fitnessPerTrial.append(fitness)
            
            #######################################
            # TRIAL: TURN LEFT
            #######################################
            # Send genotype to robot for evaluation
            self.emitterData = str(genotype)
            
            # Reset robot position and physics
            INITIAL_TRANS = [0.007, 0, 0.35]
            self.trans_field.setSFVec3f(INITIAL_TRANS)
            INITIAL_ROT = [-0.5, 0.5, 0.5, 2.09]
            self.rot_field.setSFRotation(INITIAL_ROT)
            self.robot_node.resetPhysics()
            
            # Reset the black mark position and physics
            INITIAL_TRANS = [0.01, -0.1, 0.193]
            self.mark_trans_field.setSFVec3f(INITIAL_TRANS)
            self.mark_node.resetPhysics()
        
            # Evaluation genotype 
            self.run_seconds(self.time_experiment)
        
            # Measure fitness
            fitness = self.receivedFitness
            
            # Check for Reward and add it to the fitness value here
            # Add your code here
            k = len(fitnessPerTrial) + 1  # number of this trial among the trials of this individual
            phi = k * self.receivedFitness - (k - 1) * prev_cum  # the controller reports a running mean over all trials of the same genotype, so this recovers the movement fitness of this trial alone
            prev_cum = self.receivedFitness  # keep the running mean for the next trial
            fitness = 0.5 * phi + 0.5 * self.trial_reward("left")  # half movement fitness, half reward for ending in the left arm
            
            print("Fitness: {}".format(fitness))
            
            # Add fitness value to the vector
            fitnessPerTrial.append(fitness)
            
            # End 
            currentInteraction += 1
            
        print(fitnessPerTrial)    
        
        fitness = np.mean(fitnessPerTrial)
        current = (generation,genotype,fitness)
        self.genotypes.append(current)  
        
        return fitness

    def run_demo(self):
        # Read File
        genotype = np.load(os.path.join(HERE, BEST_FILE))  # read the saved genotype from this controller's folder
        
        # Turn Left
        
        # Send Genotype to controller
        self.emitterData = str(genotype) 
        
        # Reset robot position and physics
        INITIAL_TRANS = [0.007, 0, 0.35]
        self.trans_field.setSFVec3f(INITIAL_TRANS)
        INITIAL_ROT = [-0.5, 0.5, 0.5, 2.09]
        self.rot_field.setSFRotation(INITIAL_ROT)
        self.robot_node.resetPhysics()
        
        # Reset the black mark position and physics
        INITIAL_TRANS = [0.01, -0.1, 0.193]
        self.mark_trans_field.setSFVec3f(INITIAL_TRANS)
        self.mark_node.resetPhysics()
    
        # Evaluation genotype 
        self.run_seconds(self.time_experiment) 
        
        # Measure fitness
        fitness = self.receivedFitness
        print("Fitness without reward or penalty: {}".format(fitness))
        
        # Turn Right
        
        # Send Genotype to controller
        self.emitterData = str(genotype) 
        
        # Reset robot position and physics
        INITIAL_TRANS = [0.007, 0, 0.35]
        self.trans_field.setSFVec3f(INITIAL_TRANS)
        INITIAL_ROT = [-0.5, 0.5, 0.5, 2.09]
        self.rot_field.setSFRotation(INITIAL_ROT)
        self.robot_node.resetPhysics()
        
        # Reset the black mark position and physics
        #INITIAL_TRANS = [0.01, -0.03425, 0.193]
        INITIAL_TRANS = [0.01, -0.0249, 0.193]
        self.mark_trans_field.setSFVec3f(INITIAL_TRANS)
        self.mark_node.resetPhysics()
    
        # Evaluation genotype 
        self.run_seconds(self.time_experiment)  
        
        # Measure fitness
        fitness = self.receivedFitness
        print("Fitness without reward or penalty: {}".format(fitness))    
    
    def run_optimization(self):
        # Wait until the number of weights is updated
        while(self.num_weights == 0):
            self.handle_receiver()
            self.createRandomPopulation()
        
        print(">>>Starting Evolution using GA optimization ...\n")
        seed = BASE_SEED + self.run_index  # seed of this run
        self.run_index += 1  # the next press of S uses the next seed
        random.seed(seed)  # seeds the GA's random choices (selection, crossover, mutation)
        np.random.seed(seed)  # seeds the numpy random numbers (initial population, mutation values)
        self.createRandomPopulation()  # every run starts from a fresh random population
        print("Seed: {} (evolution run {})".format(seed, self.run_index))  # show which seed is running
        run_start_wall = time.time()  # wall-clock start, for the training-cost log
        run_start_sim = self.supervisor.getTime()  # simulated-time start, for the training-cost log
        best_ever_fitness = -float("inf")  # best fitness seen so far in this run
        best_ever_genotype = None  # genotype that achieved it
        self.display.setColor(0x000000)  # black, used to clear the fitness plot
        self.display.fillRectangle(0, 0, self.width, self.height)  # clear the plot so repeated runs do not overlap
        self.display.setColor(0xFFFFFF)  # white for the legend text
        self.display.drawText("Fitness (Best - Red)", 0,0)  # redraw the legend
        self.display.drawText("Fitness (Average - Green)", 0,10)  # redraw the legend
        self.prev_best_fitness = 0.0  # restart the plotted best curve
        self.prev_average_fitness = 0.0  # restart the plotted average curve
        
        # For each Generation
        for generation in range(self.num_generations):
            print("Generation: {}".format(generation))
            current_population = []   
            # Select each Genotype or Individual
            for population in range(self.num_population):
                genotype = self.population[population]
                # Evaluate
                fitness = self.evaluate_genotype(genotype,generation)
                #print(fitness)
                # Save its fitness value
                current_population.append((genotype,float(fitness)))
                #print(current_population)
                
            # After checking the fitness value of all indivuals
            # Save genotype of the best individual
            generation_fitness = np.array([c[1] for c in current_population])  # fitness of every individual, taken before the list is sorted
            self._csv_append("evolution_individuals.csv", ["seed", "generation", "individual", "fitness"],  # log every individual's fitness
                             [[seed, generation, n, float(f)] for n, f in enumerate(generation_fitness)])  # one row per individual, for the variation plots
            best = ga.getBestGenotype(current_population);
            average = ga.getAverageGenotype(current_population);
            np.save(os.path.join(HERE, BEST_FILE),best[0])  # same file as before, but located next to this controller
            self.plot_fitness(generation, best[1], average);
            if best[1] > best_ever_fitness:  # new best of this run
                best_ever_fitness = best[1]  # remember its fitness
                best_ever_genotype = np.array(best[0], copy=True)  # and a copy of its genotype
            self._csv_append("evolution_log.csv",  # one row per generation, used for the fitness-progression figure
                             ["seed", "generation", "best", "average", "worst", "std", "best_so_far",  # column names
                              "wall_seconds", "sim_seconds"],  # elapsed real and simulated time
                             [[seed, generation, best[1], average, float(generation_fitness.min()),  # best, average and worst fitness of the generation
                               float(generation_fitness.std()), best_ever_fitness,  # spread within the generation and best so far
                               round(time.time() - run_start_wall, 1),  # wall-clock seconds since the run started
                               round(self.supervisor.getTime() - run_start_sim, 1)]])  # simulated seconds since the run started
            np.save(os.path.join(RESULTS_DIR, "best_seed{}.npy".format(seed)), best[0])  # keep the final best of every seed separately
            
            # Generate the new population using genetic operators
            if (generation < self.num_generations - 1):
                self.population = ga.population_reproduce(current_population,self.num_elite);
        
        #print("All Genotypes: {}".format(self.genotypes))
        print("GA optimization terminated.\n")   
        np.save(os.path.join(RESULTS_DIR, "best_ever_seed{}.npy".format(seed)), best_ever_genotype)  # best genotype seen at any generation of this run
        self._csv_append("evolution_runs.csv",  # one summary row per run: the training cost
                         ["seed", "population", "generations", "elite", "interaction_loops",  # run settings
                          "genotype_evaluations", "trials_per_evaluation", "sim_seconds", "wall_seconds",  # cost measures
                          "final_best", "best_ever", "final_average"],  # results of the run
                         [[seed, self.num_population, self.num_generations, self.num_elite,  # settings used
                           self.interaction_loops, self.num_population * self.num_generations,  # loops and number of genotype evaluations
                           2 * self.interaction_loops,  # each loop is one trial in each maze
                           round(self.supervisor.getTime() - run_start_sim, 1),  # simulated seconds of the run
                           round(time.time() - run_start_wall, 1), best[1], best_ever_fitness, average]])  # wall-clock seconds and final fitness values
        print("Results written to: {}".format(RESULTS_DIR))  # tell where the logs are
    
    
    def _csv_append(self, filename, header, rows):  # append rows to a CSV file in the results folder
        os.makedirs(RESULTS_DIR, exist_ok=True)  # create the results folder on first use
        path = os.path.join(RESULTS_DIR, filename)  # full path of the file
        new_file = (not os.path.exists(path)) or os.path.getsize(path) == 0  # write the header only once
        with open(path, "a", newline="") as f:  # append so that several runs share one file
            writer = csv.writer(f)  # CSV writer
            if new_file:  # first write to this file
                writer.writerow(header)  # column names
            writer.writerows(rows)  # the data rows
    def draw_scaled_line(self, generation, y1, y2): 
        # the scale of the fitness plot
        XSCALE = int(self.width/self.num_generations);
        YSCALE = 100;
        self.display.drawLine((generation-1)*XSCALE, self.height-int(y1*YSCALE), generation*XSCALE, self.height-int(y2*YSCALE));
    
    def plot_fitness(self, generation, best_fitness, average_fitness):
        if (generation > 0):
            self.display.setColor(0xff0000);  # red
            self.draw_scaled_line(generation, self.prev_best_fitness, best_fitness);
    
            self.display.setColor(0x00ff00);  # green
            self.draw_scaled_line(generation, self.prev_average_fitness, average_fitness);
    
        self.prev_best_fitness = best_fitness;
        self.prev_average_fitness = average_fitness;
  
    
if __name__ == "__main__":
    # Call Supervisor function to initiate the supervisor module   
    gaModel = SupervisorGA()
    
    # Function used to run the best individual or the GA
    keyboard = Keyboard()
    keyboard.enable(50)
    
    # Interface
    print("***************************************************************************************************")
    print("To start the simulation please click anywhere in the SIMULATION WINDOW(3D Window) and press either:")
    print("(S|s)to Search for New Best Individual OR (R|r) to Run Best Individual")
    print("***************************************************************************************************")
    
    while gaModel.supervisor.step(gaModel.time_step) != -1:
        resp = keyboard.getKey()
        if(resp == 83 or resp == 65619):
            gaModel.run_optimization()
            print("(S|s)to Search for New Best Individual OR (R|r) to Run Best Individual")
            #print("(R|r)un Best Individual or (S|s)earch for New Best Individual:")
        elif(resp == 82 or resp == 65619):
            gaModel.run_demo()
            print("(S|s)to Search for New Best Individual OR (R|r) to Run Best Individual")
            #print("(R|r)un Best Individual or (S|s)earch for New Best Individual:")