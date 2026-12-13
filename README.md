
# F21RO Intelligent Robotics - Coursework 2

## Comparing BBR, ER and NR on a Memory-Dependent T-Maze

**Group 26 MSc Postgraduate | Heriot-Watt University 2026–2027**

### Group Members

| Name | Student ID |
|---|---|
| Yash Nadkarni | H00410472 |
| Manav Parmar | H00552843 |
| Gunasai Anumulapally | H00557945 |
| Shyam Agarwal | H00553801 |

---

## Table of Contents

1. Project Overview
2. Development Environment and Dependencies
3. Project Structure
4. General Execution Information
5. Experimental Data, Logs and Generated Outputs
6. Task 1 - Behaviour-Based Robotics (BBR)
7. Task 2 - Evolutionary Robotics (ER)
8. Task 3 - Neurorobotics (NR)
9. Task 4 - Comparative Evaluation
10. Reproducibility
11. Acknowledgements and AI Assistance

---

## 1. Project Overview

This project implements and compares three bio-inspired robotic control approaches for a simulated e-puck robot navigating a memory-dependent T-maze in Webots.

The three approaches are:

- **Behaviour-Based Robotics (BBR)** 
- **Evolutionary Robotics (ER)**
- **Neurorobotics (NR)**

Each controller is evaluated on two maze configurations:

| Configuration | Black Marker | Required Direction |
|---|---|---|
| T-Maze A | Absent | Left |
| T-Maze B | Present | Right |

The objective is to investigate how information from an earlier sensory observation influences subsequent navigation decisions and to compare the three approaches in terms of performance, robustness, efficiency, memory, interpretability and computational cost.

### 1.1 Common Simulation Parameters

The final comparative evaluation uses the following shared simulation constraints:

| Parameter | Value |
|---|---|
| Robot | e-puck |
| Proximity sensors | 8 |
| Ground sensors | 3 |
| Wheel motors | 2 |
| Simulation timestep | 32 ms |
| Trial time limit | 60 simulated seconds |
| Wheel velocity bounds | −6.28 to +6.28 rad/s |
| Nominal initial pose | Shared across all controllers |
| Maze configurations | T-Maze A and T-Maze B |

The supplied maze geometry, reward zones and prescribed marker positions are retained. No additional GPS sensor is used by the robot controllers.

---

## 2. Development Environment and Dependencies

### 2.1 Required Software

- Python 3
- Webots R2023b


### 2.2 Coursework Libraries

The executable controller, evolutionary training and evaluation implementations are restricted to the libraries permitted by the coursework specification:

- Python standard library
- NumPy
- Webots-provided Python libraries
- Scikit-learn for PCA plotting


The libraries can be installed using:

```powershell
python -m pip install numpy scikit-learn
```


### 2.3 Optional Visualization Libraries

Experimental plotting scripts use additional libraries for generating graphs and figures:

- Matplotlib
- Pandas

The libraries can be installed using:

```powershell
python -m pip install matplotlib pandas
```

It is highly recommended to install these libraries, just to ensure nothing goes wrong.

---

## 3. Project Structure

The project is divided into separate directories according to the four main implementation and evaluation tasks.

| Directory | Description |
|---|---|
| `BBRbotics/` | Behaviour-based controller implementation, behaviour selection and subsumption logic |
| `ERbotics/` | Neural architectures, genetic algorithm, fitness functions, experimental configurations, evolutionary training and validation utilities |
| `neurobotics/` | LIF neurons, sensory encoding, spike decoding, complete SNN implementation and neural experiments |
| `Task4botics/` | Shared evaluation configurations, trial scheduling, comparative results and evaluation utilities |
| `controllers/` | Executable Webots robot controllers and supervisors |
| `worlds/` | Webots simulation world and associated environment resources |
| `README.md` | Project documentation, execution instructions and reproducibility information; what you're reading right now, Hi! |

The core implementation modules are separated from the executable Webots controllers so that the same controller logic can be reused during standalone demonstrations and comparative evaluation.

---

## 4. General Execution Information

### 4.1 Project Directory

Extract the complete submission archive before executing any files.

Preserve the existing directory hierarchy, as the implementation modules, Webots controllers, configuration files and world resources depend on their relative locations within the project.

**Terminal commands should be executed from the project root directory.**

### 4.2 Types of Python Files

The project contains four main categories of Python files:

- **Implementation modules:** Contain reusable algorithms, classes and functions imported by other scripts.
- **Webots controllers:** Executed through Webots and responsible for robot control, supervisor operations or simulation experiments.
- **Standalone experimental scripts:** Executed through a Python terminal to test algorithms, compare configurations or analyse recorded results.
- **Visualization scripts:** Generate graphs from experimental outputs and recorded simulation data.

Not every Python file is need to be executed directly for demonstarting the core aspects of the project.


### 4.3 Execution Order

The final BBR, ER and NR controllers can be demonstrated independently.

The final evolved ER genome is included in the submission, so repeating the evolutionary training process is not required to demonstrate the selected ER controller.

Development experiments and component tests are retained for verification and reproducibility. They do not need to be executed before running the final controllers.

Experiments that depend on some of the previously generated data must be executed in the order specified in their corresponding task sections.

### 4.4 Webots World and Initial Positions

Open the following world file in Webots:

`worlds/e-puck_Robotics_TMaze_Webots2023.wbt`

The following translations should be used for the nominal starting conditions. All coordinates are in metres.

| Object | X | Y | Z |
|---|---:|---:|---:|
| e-puck | 0.007 | 0 | 0.35 |
| Black marker (Maze A) | 0.01 | -0.1 | 0.193 |
| Black marker (Maze B) | 0.01 | -0.0249 | 0.193 |

The initial e-puck rotation is:

`-0.5773502691896258 0.5773502691896258 0.5773502691896258 2.09`

These values correspond to the Webots axis-angle rotation field.

### 4.5 Switching Between Maze A and Maze B

For standalone controller demonstrations:

1. Pause and reset the simulation.
2. Locate the e-puck in the Webots Scene Tree and verify its initial translation and rotation.
3. Locate the black marker (`DEF Mark`) in the Scene Tree and expand its translation field.
4. Manually set its Y coordinate to:
   - Maze A: -0.1 (marker hidden below the floor).
   - Maze B: -0.0249 (marker visible).
5. Assign the required controller and start the simulation.

The X and Z coordinates of the marker should remain unchanged.

Reset the simulation before every new trial to restore the robot's initial pose and clear the controller's internal state. Verify the marker position again after resetting.

Automated experiments may handle robot initialization, marker positioning and trial resets automatically.

---

## 5. Experimental Data, Logs and Generated Outputs

### 5.1 Submission Size and Historical Logs

During development, numerous experiments were conducted to investigate controller architectures, alternative implementations, parameter configurations, navigation performance and robustness.

These experiments generated substantial quantities of CSV recordings, diagnostic logs, evolutionary results and visualizations.

To reduce the size of the submitted code archive, historical controller-generated CSV files and logs have been omitted. Superseded development experiments and unnecessary generated outputs have also been removed.

The retained implementations and experimental scripts allow the corresponding outputs to be regenerated where their required inputs and configurations are available.

### 5.2 Regenerating Experimental Outputs

The individual controller and experiment descriptions specify:

- The purpose of the experiment.
- The required controller assignments or terminal commands.
- Any required configuration files or input recordings.
- The location of generated output files.
- The information contained in the generated files.
- The corresponding plotting or analysis scripts, where applicable.

Output directories may not exist in the initial submission if their historical contents have been removed. They are generated during execution where supported by the corresponding scripts.

Some analysis scripts require fresh simulation recordings to be generated before they can be executed.

**Random seeds** and experimental configurations are documented to support reproducibility. However, differences in hardware, software environments and simulation behaviour may affect regenerated results, particularly execution-time measurements.

---


## 6. Task 1 - Behaviour-Based Robotics (BBR)

### 6.1 Required Files

| File | Description |
|---|---|
| `BBRbotics/BBRController.py` | Implements forward locomotion, left-wall following, right-wall following, obstacle avoidance, sensor calibration and subsumption-based behaviour arbitration. |
| `controllers/BBR_final/BBR_final.py` | Executes the final BBR controller in Webots by acquiring sensor readings and applying the resulting wheel velocities. |

`BBRController.py` is imported automatically and does not need to be executed separately.

### 6.2 Running the Final BBR Controller

1. Open the Webots world specified in Section 4.4.
2. Reset the simulation and configure the black marker for Maze A or Maze B as described in Section 4.5.
3. Select the e-puck in the Scene Tree and set its `controller` field to `BBR_final`.
4. Set the GA supervisor's `controller` field to `<none>`.
5. Run the simulation.

The robot should begin navigating after a brief initialization period.

- **Maze A:** The robot follows the left wall and turns left at the junction.
- **Maze B:** Detecting the black marker activates right-wall following, causing the robot to turn right at the junction.

Reset the simulation before testing the other maze configuration.

The standalone controller runs continuously and does not generate output files. For automated trials, termination conditions, performance measurements and trajectory recordings, refer to Task 4.

### 6.3 Optional Experiments

The final BBR controller does not require any preliminary experiments or training.

Quantitative evaluation of the final BBR implementation, including robustness against starting-position and heading variations, can be performed using the common evaluation framework described in Task 4.

---

## 7. Task 2 - Evolutionary Robotics (ER)


### 7.1 Required Files

#### Implementation Modules (`ERbotics/`)

| File | Description |
|---|---|
| `MLP.py` | Multi-layer perceptron used by the final evolved controller. |
| `DeepMLP.py` | Alternative MLP architecture with multiple hidden layers. |
| `RNN.py` | Recurrent neural network with internal temporal state. |
| `CTRNN.py` | Continuous-time recurrent neural network. |
| `GeneticAlgorithm.py` | Population initialization, parent selection, crossover, mutation and elitism. |
| `FitnessFunction.py` | Fitness formulations used to evaluate candidate controllers. |
| `SensorNormalizer.py` | Sensor normalization and alternative preprocessing methods. |
| `MazeGeometry.py` | Maze boundaries, navigation progress, reward zones and geometric contact detection. |
| `TrialEvaluator.py` | Trial termination, navigation metrics and performance evaluation. |
| `TrainingProtocol.py` | Communication between the evolutionary supervisor and robot controller. |
| `ExperimentRunner.py` | Evolutionary experiment execution, checkpointing and recovery. |
| `ValidateGenome.py` | Candidate genome selection and independent validation. |
| `RobustnessEvaluation.py` | Candidate robustness, marker masking and artificial cue experiments. |
| `launch_campaign.py` | Automated execution of multiple evolutionary experiments and validation runs. |

Except for `launch_campaign.py` and the candidate-selection utility in `ValidateGenome.py`, these files are imported automatically by the corresponding controllers and do not need to be executed directly.

#### Webots Controllers

| File | Description |
|---|---|
| `controllers/ER_final/ER_final.py` | Executes the final evolved MLP without further training. |
| `controllers/ER_final/genome.json` | Final selected genome and network configuration. |
| `controllers/ER_training/ER_training.py` | Executes candidate neural networks during evolutionary training and evaluation. |
| `controllers/ER_supervisor/ER_supervisor.py` | Manages evolutionary training, validation, robot resets, maze switching and performance measurements. |

### 7.2 Running the Final ER Controller

1. Open the Webots world specified in Section 4.4.
2. Reset the simulation and configure the black marker for Maze A or Maze B as described in Section 4.5.
3. Set the e-puck's controller to `ER_final`.
4. Set the GA supervisor's controller to `<none>`.
5. Run the simulation.

The robot loads the selected genome automatically and begins navigating after a brief initialization period.

- **Maze A:** The intended behaviour is to turn left at the junction.
- **Maze B:** The intended behaviour is to turn right at the junction.

Reset the simulation before testing the other maze configuration.

The standalone controller runs continuously and does not generate output files. Due to the evolved controller's sensitivity to its starting pose, successful navigation is not guaranteed in every trial.

Evolutionary training is not required to run this controller.

### 7.3 Running Evolutionary Experiments

For all evolutionary training and validation experiments, configure the Webots controllers as follows:

| Node | Controller |
|---|---|
| e-puck | `ER_training` |
| GA Supervisor | `ER_supervisor` |

Save the world after assigning these controllers.

The supervisor automatically handles robot initialization, marker positioning, maze switching, trial termination and state resets. Manual switching between Maze A and Maze B is not required.

#### 7.3.1 Pilot Experiment

The default configuration is:

`ERbotics/configurations/pilot.json`

This performs a small evolutionary experiment using a population of 5 individuals over generations 0–3.

Simply run the simulation in Webots using the controller assignments above, without specifying an alternative experiment configuration.

This is recommended for checking that evolutionary training and supervisor communication work before launching larger experiments.

**Generated outputs:**

`controllers/ER_supervisor/RESULTS_<timestamp>/`

#### 7.3.2 Running the Complete Experimental Campaign

The main experimental campaign is defined in:

`ERbotics/configurations/second_campaign.json`

The campaign contains 46 evolutionary experiments and their corresponding validation runs.

The configuration files investigate:

| Configuration Prefix | Experiment |
|---|---|
| `S_` | Alternative fitness formulations |
| `N_` | Sensor normalization |
| `H_` | Hidden-layer size |
| `T_` | Tournament selection size |
| `G_` | Mutation strength |
| `L_` | Full evolutionary experiments and architecture comparisons |

The final selected controller originated from `L_MLP_seed42.json`.

Before launching the campaign:

1. Assign `ER_training` and `ER_supervisor` in Webots.
2. Save the world and close Webots.
3. Open a terminal in the project root.
4. Ensure the required Python libraries are installed.

The following command is for Windows PowerShell. Adjust the Webots executable path according to your installation.

```powershell
python ERbotics/launch_campaign.py `
    --webots "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe" `
    --world "worlds/e-puck_Robotics_TMaze_Webots2023.wbt" `
    --campaign "ERbotics/configurations/second_campaign.json" `
    --output "ERbotics/CAMPAIGN_RESULTS/second_campaign_001" `
    --no-rendering
```

The launcher automatically starts Webots in fast mode, executes the configured experiments, validates candidate genomes and generates comparative graphs.

Matplotlib and Scikit-learn are required for the automatic graph generation.

The complete campaign may take several hours depending on the hardware. Interrupted campaigns can be resumed using the same command, output directory and unchanged configurations. Completed trials are preserved.

Use a new output directory when starting a fresh campaign or modifying its configuration.

#### 7.3.3 Running an Individual Experiment

Individual configurations can also be executed without running the entire campaign.

For example, the following PowerShell commands execute the evolutionary experiment that produced the final selected MLP:

```powershell
$env:ER_CONFIG = "ERbotics/configurations/L_MLP_seed42.json"
$env:ER_RUN_DIR = "ERbotics/CAMPAIGN_RESULTS/MLP_individual_001"

& "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe" `
    --batch --mode=fast --no-rendering `
    "worlds/e-puck_Robotics_TMaze_Webots2023.wbt"
```

The supervisor pauses the simulation upon completion. Close Webots and clear the environment variables afterwards:

```powershell
Remove-Item Env:ER_CONFIG, Env:ER_RUN_DIR -ErrorAction SilentlyContinue
```

Other evolutionary configurations can be executed by changing `ER_CONFIG` and specifying an appropriate output directory.

### 7.4 Generated Evolutionary Results

Each evolutionary experiment generates its own results directory.

The campaign launcher additionally generates execution logs, recovery audits and `summary.json`, which records the completion status of each experiment.

The highest training fitness does not necessarily identify the most suitable final controller. The submitted genome was selected through separate validation.

### 7.5 Optional Webots Experiments

The following experiments are not required to execute the final ER controller but were used to investigate its development, verification and limitations.

#### 7.5.1 Diagnostic Experiments

**Controller:** `controllers/ER_diagnostics/ER_diagnostics.py`

Investigates stationary behaviour, forward movement, rotation, navigation, wall contacts and real-time versus fast-mode simulation.

| Node | Controller |
|---|---|
| e-puck | `ER_diagnostics` |
| GA Supervisor | `<none>` |

Run the simulation. The diagnostic controller automatically executes the configured tests and pauses upon completion.

**Generated outputs:**

`controllers/ER_diagnostics/RESULTS_<timestamp>/`


#### 7.5.2 Collision Detection Verification

**Controller:** `controllers/ER_diagnostics_v2/ER_diagnostics_v2.py`

Compares geometric and Webots contact-point detection methods, including classification agreement and computational cost.

| Node | Controller |
|---|---|
| e-puck | `ER_diagnostics_v2` |
| GA Supervisor | `<none>` |

Run the simulation. All configured diagnostic trials are executed automatically.

**Generated outputs:**

`controllers/ER_diagnostics_v2/RESULTS_<timestamp>/`


### 7.6 Optional Python Tests

The following scripts verify individual components of the ER implementation without requiring Webots.

All scripts are located in `ERbotics/TESTS_EXPERIMENTS/`.

| Script | Purpose |
|---|---|
| `TEST_networks.py` | Neural network calculations, genome sizes, recurrent state, normalization and reset behaviour. |
| `TEST_ga.py` | Genetic algorithm operations, initialization, reproducibility and genome bounds. |
| `TEST_fitness.py` | Fitness calculations, maze geometry and trial evaluation. |
| `TEST_protocol.py` | Communication packet encoding, decoding and validation. |
| `TEST_runner.py` | Evolutionary checkpointing and interrupted experiment recovery. |

Execute any test from the project root using:

```powershell
python ERbotics/TESTS_EXPERIMENTS/TEST_networks.py
```

Replace the filename with the desired test script.

The tests report their results in the terminal and do not generate persistent output files.

### 7.7 Optional Analysis and Plotting Scripts

These scripts analyse previously generated experimental data. They are not required for running the final controller.


#### 7.7.1 Evolutionary Progression Graphs

**Script:** `ERbotics/TESTS_EXPERIMENTS/TEST_plot_evolution.py`

Generates graphs illustrating fitness progression, population diversity, fitness distributions, population convergence and navigation success throughout evolution.

```powershell
python ERbotics/TESTS_EXPERIMENTS/TEST_plot_evolution.py "ERbotics/CAMPAIGN_RESULTS/second_campaign_001/L_MLP_seed42"
```

The input can be an evolutionary results directory or a ZIP archive containing the results.

**Generated outputs:**

`ERbotics/TESTS_EXPERIMENTS/GRAPHS_TEST_plot_evolution/<experiment_name>/`

- PNG graphs illustrating evolutionary progression.
- `generations.csv` — Generation-level statistics.
- `individuals.csv` — Individual population statistics.
- `trials.csv` — Navigation trial results.
- `pca.csv` — Population genomes projected into two dimensions using PCA.

#### 7.7.2 Campaign Comparison

**Script:** `ERbotics/TESTS_EXPERIMENTS/TEST_compare_campaign.py`

Compares independently validated controllers across fitness formulations, neural architectures and evolutionary configurations.

```powershell
python ERbotics/TESTS_EXPERIMENTS/TEST_compare_campaign.py "ERbotics/CAMPAIGN_RESULTS/second_campaign_001"
```

The campaign directory must contain the completed validation results and their corresponding training configurations.

**Generated outputs:**

`ERbotics/TESTS_EXPERIMENTS/GRAPHS_TEST_compare_campaign/<campaign_name>/`

---

## 8. Task 3 - Neurorobotics (NR)


### 8.1 Required Files

#### Implementation Modules (`neurobotics/`)

| File | Description |
|---|---|
| `NeuroboticsSNN.py` | Complete 21-neuron spiking neural network implementing navigation, obstacle avoidance, recurrent memory and direction selection. |
| `LIF_neuron.py` | Leaky integrate-and-fire neuron implementation. |
| `DeterministicRateEncoder.py` | Converts normalized sensory readings into spike trains. |
| `BidirectionalMotorDecoder.py` | Converts forward and reverse motor-neuron activity into wheel velocities. |
| `SlidingWindowDecoder.py` | Decodes neural activity using a six-timestep spike-count window. |

These modules are imported automatically by the corresponding controllers and do not need to be executed separately.

#### Webots Controllers

| File | Description |
|---|---|
| `controllers/epuck_python_NR/epuck_python_NR.py` | Executes the final SNN in closed-loop navigation. |
| `controllers/parameter_sensitivity/parameter_sensitivity.py` | Evaluates the effects of varying neural memory parameters. |
| `controllers/open_loop_replay/open_loop_replay.py` | Records and replays sensory inputs to investigate neural computation and memory. |

### 8.2 Running the Final NR Controller (Task 3.B)

1. Open the Webots world specified in Section 4.4.
2. Reset the simulation and configure the black marker for Maze A or Maze B as described in Section 4.5.
3. Set the e-puck's controller to `epuck_python_NR`.
4. Set the GA supervisor's controller to `<none>`.
5. Run the simulation.

- **Maze A:** The robot navigates towards the junction and selects the left branch.
- **Maze B:** Marker detection activates recurrent neural memory, causing the robot to select the right branch at the junction.

Reset the simulation before testing the other maze configuration.

The controller runs continuously and generates a unique CSV recording for each execution.

**Generated outputs:**

`controllers/epuck_python_NR/LOGS_NR/`

The recordings contain raw and normalized sensor readings, neural spikes, membrane potentials, motor commands and robot positions.

### 8.3 Parameter Sensitivity (Task 3.C)

**Controller:** `controllers/parameter_sensitivity/parameter_sensitivity.py`

Investigates the effects of varying the parameters of the three recurrent memory neurons (M1–M3) on cue retention, direction selection and navigation performance.

| Experiment | Parameter Values |
|---|---|
| Firing threshold | 0.75, 0.9, 1.0, 1.05, 1.2 |
| Membrane time constant (s) | 0.05, 0.075, 0.1, 0.125, 0.15 |

Each full experiment consists of 30 trials, with three repetitions per parameter value in each maze.

#### Webots Setup

| Node | Controller |
|---|---|
| e-puck | `parameter_sensitivity` |
| GA Supervisor | `<none>` |

The controller automatically handles robot resets, marker positioning, neural parameter changes and trial termination.

Fast simulation mode is recommended.

#### Running the Time Constant Experiment

Set `pilot_mode = False` in `parameter_sensitivity.py` to execute the full experiment. Setting it to `True` performs a smaller six-trial pilot experiment.

Run the simulation using the controller assignments above.

**Generated outputs:**

`neurobotics/TASK_3C/Experiment_02_TimeConstant/RESULTS/<timestamp>/`

The directory contains the experiment configuration, detailed neural recordings and trial summaries.

#### Running the Firing Threshold Experiment

The firing threshold experiment varies the thresholds of M1–M3 while retaining the baseline membrane time constant of 0.1 seconds.

The current version of `parameter_sensitivity.py` implements the time constant experiment only. The threshold-sweep implementation must be restored to regenerate the firing threshold results.

Previously generated threshold figures and the experiment configuration are retained in:

`neurobotics/TASK_3C/Experiment_01_Threshold/`

### 8.4 Open-Loop Replay (Task 3.D)

**Controller:** `controllers/open_loop_replay/open_loop_replay.py`

Records closed-loop navigation in both mazes and replays the recorded sensory inputs through the SNN without applying motor commands.

Two replay configurations are evaluated:

- **Exact replay:** Original neural parameters are retained to verify reproducibility.
- **Altered replay:** The firing thresholds of M1–M3 are increased from 1.0 to 1.2 to investigate their influence on direction selection.

#### Webots Setup

| Node | Controller |
|---|---|
| e-puck | `open_loop_replay` |
| GA Supervisor | `<none>` |

Run the simulation. The controller automatically records navigation, resets the network and performs both replay configurations for each maze.

No previously generated CSV recordings are required.

Fast simulation mode is recommended.

**Generated outputs:**

`neurobotics/TASK_3D/RESULTS/<timestamp>/`

The directory contains closed-loop recordings, exact and altered replay recordings, the experiment configuration and `replay_summary.csv`, which compares neural and motor outputs between recordings and replays.

### 8.5 Optional Python Experiments

The following directories contain standalone experiments conducted during the development of the final SNN.

| Directory (`neurobotics/`) | Purpose |
|---|---|
| `neuronTESTS/` | LIF dynamics, firing thresholds, leakage and membrane time constants. |
| `synapseTESTS/` | Excitatory and inhibitory connections and spatial summation. |
| `snnTESTS/` | Network dynamics, recurrent connections and state resets. |
| `encodingTESTS/` | Sensory encoding methods and robustness against noise. |
| `decoderTESTS/` | Comparison of exponential filtering, sliding-window and bidirectional motor decoding. |
| `memoryTESTS/` | Recurrent neural memory, retention and resistance to disturbances. |
| `circuitTESTS/` | Neural locomotion and turning mechanisms. |
| `circuitTESTS_2/` | Sensory processing and marker detection. |
| `circuitTESTS_3/` | Neural memory and junction detection. |
| `circuitTESTS_4/` | Direction selection and neural turn termination. |
| `circuitTESTS_5/` | Integration and testing of the complete SNN. |

These experiments do not require Webots and are not prerequisites for running the final NR controller.

Execute the desired `TEST_*.py` script from the project root. For example:

```powershell
python neurobotics/neuronTESTS/TEST_firing_threshold.py
```


Depending on the experiment, generated CSVs and graphs are saved within the corresponding experimental directory or its generated output subdirectories.

The `neurobotics/archived_files/` directory contains earlier implementations of the SNN and exponential-filter decoder. These are retained as dependencies for some experimental comparisons and should not be removed.

### 8.6 Optional Analysis and Plotting Scripts

These scripts generate the figures used to analyse neural behaviour and present the experimental findings.

#### 8.6.1 Closed-Loop Navigation Graphs

**Script:** `neurobotics/TASK_3B/plot_task3b_results.py`

Generates synchronized sensory, neural and motor activity graphs, cue-retention comparisons, direction-selection graphs and navigation trajectories.

First execute the open-loop replay experiment described in Section 8.4, which also generates the required closed-loop recordings.

```powershell
python neurobotics/TASK_3B/plot_task3b_results.py "<Task 3D results directory>"
```

Replace the argument with the generated results directory containing `maze_A_rep_1_closed_loop.csv` and `maze_B_rep_1_closed_loop.csv`.

**Generated outputs:**

`neurobotics/TASK_3B/GRAPHS_plot_task3b_results/`

#### 8.6.2 Parameter Sensitivity Graphs

Generate graphs comparing navigation performance and neural memory retention across the tested parameter values.

**Firing threshold:**

```powershell
python neurobotics/TASK_3C/Experiment_01_Threshold/plot_threshold_results.py "<threshold results directory>"
```

**Membrane time constant:**

```powershell
python neurobotics/TASK_3C/Experiment_02_TimeConstant/plot_time_constant_results.py "<time constant results directory>"
```

Both scripts require their corresponding full 30-trial experiment results.

**Generated outputs:**

- `neurobotics/TASK_3C/Experiment_01_Threshold/GRAPHS_plot_threshold_results/`
- `neurobotics/TASK_3C/Experiment_02_TimeConstant/GRAPHS_plot_time_constant_results/`

#### 8.6.3 Open-Loop Replay Graphs

**Script:** `neurobotics/TASK_3D/plot_replay_results.py`

Compares neural and motor activity between closed-loop navigation, exact replay and altered replay.

First execute the experiment described in Section 8.4.

```powershell
python neurobotics/TASK_3D/plot_replay_results.py "<Task 3D results directory>"
```

**Generated outputs:**

`neurobotics/TASK_3D/GRAPHS_plot_replay_results/`

#### 8.6.4 Neural Dynamics, Encoding and Decoding Graphs

The following scripts generate explanatory figures.

| Script (`neurobotics/TESTS_EXPERIMENTS/`) | Purpose |
|---|---|
| `TEST_lif_presentation.py` | Demonstrates membrane potential accumulation, leakage, firing and resetting. |
| `TEST_encoding_decoding_presentation.py` | Demonstrates deterministic rate encoding and bidirectional motor decoding. |

Execute directly from the project root:

```powershell
python neurobotics/TESTS_EXPERIMENTS/TEST_lif_presentation.py

python neurobotics/TESTS_EXPERIMENTS/TEST_encoding_decoding_presentation.py
```

No previous experimental recordings are required.

Generated graphs and CSVs are saved in `GRAPHS_<script_name>/` directories alongside the scripts.

---

## 9. Task 4 - Comparative Evaluation

### 9.1 Required Files

| File | Description |
|---|---|
| `Task4botics/Evaluation.py` | Defines the experimental conditions, trial scheduling and common interface for the three controllers. |
| `controllers/task4_evaluator/task4_evaluator.py` | Manages automated trials, robot resets, maze switching, performance measurements and result logging. |
| `controllers/task4_robot/task4_robot.py` | Executes the selected BBR, ER or NR controller using a common sensor and motor interface. |

The evaluation framework imports the final implementations from `BBRbotics/`, `ERbotics/` and `neurobotics/`, including the selected ER genome.

No additional training or controller tuning is required.

### 9.2 Running the Comparative Evaluation

1. Open the Webots world specified in Section 4.4.
2. Assign the following controllers:

| Node | Controller |
|---|---|
| e-puck | `task4_robot` |
| GA Supervisor | `task4_evaluator` |

3. Save the world and close Webots.
4. Open a terminal in the project root directory.

The evaluation framework automatically handles robot initialization, marker positioning, controller selection, starting-pose perturbations, state resets and trial termination.

Manual switching between Maze A and Maze B is not required.

#### 9.2.1 Evaluation Modes

Three evaluation modes are available:

| Mode | Trials | Purpose |
|---|---:|---|
| `pilot` | 6 | Verifies that all three controllers execute correctly in both mazes. |
| `reset` | 12 | Verifies repeated initialization and starting-pose perturbations. |
| `full` | 270 | Executes the complete comparative evaluation used in the poster and video. |

The default mode is `pilot`, which can be executed directly by running the simulation in Webots.

#### 9.2.2 Running the Full Evaluation

The following PowerShell commands execute the complete 270-trial experiment in fast simulation mode. Adjust the Webots executable path according to your installation.

```powershell
$env:TASK4_MODE = "full"
$env:TASK4_RUN_DIR = Join-Path (Get-Location).Path "Task4botics/RESULTS/full_001"

& "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe" `
    --batch --mode=fast --no-rendering `
    "worlds/e-puck_Robotics_TMaze_Webots2023.wbt"
```

Webots closes automatically upon completion.

Clear the environment variables afterwards:

```powershell
Remove-Item Env:TASK4_MODE, Env:TASK4_RUN_DIR -ErrorAction SilentlyContinue
```

The pilot and reset experiments can be executed using the same procedure by changing `TASK4_MODE` and specifying a separate output directory.

Interrupted experiments can be resumed using the same output directory, provided the configuration, source files and completed trial recordings remain unchanged.

Use a new output directory when starting a fresh experiment.

#### 9.2.3 Experimental Conditions

The full evaluation consists of 90 trials per controller.

| Starting Condition | Trials per Controller |
|---|---:|
| Nominal starting pose | 10 |
| Lateral displacement (-10 mm) | 10 |
| Lateral displacement (+10 mm) | 10 |
| Heading variation (-5°) | 10 |
| Heading variation (+5°) | 10 |
| Random heading variation (±5°) | 40 |
| **Total** | **90** |

Trials are distributed equally between Maze A and Maze B.

Random heading variations are generated using seeds 1000–1019 and shared across all three controllers. Trial execution order is shuffled using seed 42.

### 9.3 Generated Results

Results are saved in the directory specified by `TASK4_RUN_DIR`.

If no directory is specified, results are generated in:

`Task4botics/RESULTS/<timestamp>/`


The recorded metrics include navigation success, wrong turns, wall contacts, completion time, path length, wheel-motion effort, minimum wall clearance and controller computation time.

Completion time, path length and wheel-motion effort comparisons are based on successful trials only. Controller computation time excludes simulation physics, communication and data logging.

### 9.4 Optional Plotting Scripts

**Script:** `Task4botics/TESTS_EXPERIMENTS/TEST_plot_task4.py`

Generates comparative graphs for navigation success, robustness, completion time, path length, wheel-motion effort, wall clearance, contact duration, computational cost and robot trajectories.

First complete the evaluation described in Section 9.2.

```powershell
python Task4botics/TESTS_EXPERIMENTS/TEST_plot_task4.py "Task4botics/RESULTS/full_001"
```

The input can be a completed results directory or a ZIP archive containing the results.

Matplotlib and Pandas are required for graph generation.

**Generated outputs:**

`Task4botics/TESTS_EXPERIMENTS/GRAPHS_TEST_plot_task4/`

This directory contains the comparative graphs and CSV summaries used for further analysis and presentation.

---

## 10. Reproducibility

### 10.1 Final Evolved Genome

The selected ER genome is stored at:

`controllers/ER_final/genome.json`

This file contains the evolved parameters required by the final MLP controller.

The selected genome is used for both standalone ER demonstrations and the common comparative evaluation.

Evolutionary training is therefore not required before executing the final ER controller.

### 10.2 Experimental Configurations and Random Seeds

Evolutionary experiment configurations are stored within:

`ERbotics/configurations/`

These configurations specify the applicable neural architectures, fitness formulations, evolutionary hyperparameters and random seeds.

The final selected ER controller originated from the standard MLP evolutionary experiment with random seed 42.


### 10.3 Comparative Evaluation

The final comparative evaluation consists of 270 trials, distributed equally between BBR, ER and NR.

Each controller is evaluated under nominal starting conditions, controlled starting-pose perturbations and randomized heading variations in both maze configurations.

The final controllers are evaluated without further parameter tuning.


---

## 11. Acknowledgements and AI Assistance

### 11.1 Coursework and Lab FIles

The supplied Intelligent Robotics Lab4 resources and lecture materials provided the foundation for the simulation environment and relevant controller implementations.

Relevant lab code was adapted and extended to support the requirements of the coursework.

### 11.2 Generative AI Assistance

OpenAI's ChatGPT was used to assist with implementation, debugging, experimental automation, technical explanations and comparison of alternative approaches, the results of which were reviewed and evaluated through component testing and examination of generated results.

Further details are provided in the AI Reflective Statement.
