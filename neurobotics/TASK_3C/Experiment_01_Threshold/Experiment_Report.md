# Task 3.C — Experiment 01: Firing threshold


## Aim
Investigate how changing the firing threshold of the three recurrent memory neurons (M1, M2, M3) affects cue acquisition, sustained neural activity and correct T-maze decisions. This is a sensitivity study, not further controller optimization. Task 3.C requires predictions before manipulation, one parameter at a time, and interpretation of neural and behavioural effects (Coursework_2_2026_BBR_ER_NR.pdf, p. 10).

The LIF model uses Euler integration: **V_next = V + (dt/tau)*(-V + R*I)**. A spike occurs when V_next >= threshold, followed by reset to zero. With dt=0.032 s, tau=0.1 s and R=1, this becomes V_next = 0.68*V + 0.32*I.


## Pre-experiment Predictions
| Threshold | Neural prediction | Behavioural prediction |
|---|---|---|
| 0.75 | Isolated MARKER input can activate M1; greater risk of false memory | Possible wrong right turn in marker-absent maze if spurious MARKER spikes occur |
| 0.90 | Isolated input from rest remains insufficient; easier integration than baseline | Likely correct turns, potentially altered activation timing |
| 1.00 | Baseline calibrated memory dynamics | Correct left without marker and right with marker expected |
| 1.05 | Single recurrent input from rest no longer immediately fires a neuron; possible altered synchrony | Possible weak or mistimed memory influence, wrong left turn with marker |
| 1.20 | Greater difficulty initiating and sustaining recurrent activity | Greater risk of missed cue or incorrect selection; failure is not guaranteed |

These are conditional predicitons. Lower threshold does not guarantee false activation in the absence of a spurious input, and higher threshold does not guarantee memory loss. Marker detector parameters remain fixed, although later closed-loop trajectories can change its input.

## Variables
**Independent variable:** common firing threshold of M1, M2 and M3 only (0.75, 0.90, 1.00, 1.05, 1.20). Marker presence is a crossed test condition, not a neural parameter manipulation.

**Controlled variables:** memory tau 0.1 s; R=1; reset=0; all other thresholds 1; timer tau 0.3 s; other tau 0.1 s; all synaptic weights, sensory normalization and 25 Hz encoders unchanged; avoidance inhibition -0.375; decoder six steps (192 ms); reference 31.25 Hz; wheel limit 6.28 rad/s; 32 ms timestep; same world, initial pose and fresh neural state. No retuning.

**Dependent variables:** marker and memory spike counts; first activation times; memory firing rates between marker-exit proxy and first junction and in the ten steps before first junction; selection direction and spike counts; turn activity; correct/wrong branch or timeout; duration, path length, clearance and detected wall contacts. Record all membrane potentials, sensor readings and motor commands.

## Methodology
Use the existing Webots supervisor experiment harness, adapted from decoder_refinement.py. Each trial restores translation [0.007,0,0.35], rotation [-0.5,0.5,0.5,2.09], marker visible or hidden at its established position, resets robot physics and settles for 32 steps. Instantiate a fresh finalized SNN and replace only the three memory LIF instances with the chosen threshold. Sensor-to-network-to-wheel feedback runs every 32 ms. Supervisor position/contact data are for observation and termination only, never SNN input.

Pilot: baseline, 0.75 and 1.20, one repetition per maze (6 trials). Full experiment: all five thresholds, three repetitions per maze (30 trials). Pilot results are separate from full results. Fixed order baseline then alternatives; no random seed control added to the existing harness. Repeatability does not imply independent randomized trials.

Stop when |x| >= 0.36 m within the branch corridor (-0.212401 < z < -0.107401), or after at most 937 steps (29.984 s). This is the established diagnostic endpoint, not the formal Task 4 reward-zone criterion. Correct branch is negative x without marker, positive x with marker. Retention interval uses first z <= 0.153 m as an approximate marker-exit proxy; missing intervals are blank, not zero. First marker spike may be a startup transient; first-marker-to-memory delay is descriptive, not necessarily true cue acquisition latency. The pre-junction rate uses up to ten samples before the first junction spike, avoiding an assumption of synchronous memory firing. Wall contacts use matched coordinates from robot and wall contact reports; clearance is an approximate circular-footprint metric.

Save raw samples, per-trial summary and configuration JSON under RESULTS/<run_id>. Compare both maze conditions separately, then summarize counts and variability across repetitions. Plot representative memory potentials/spikes, marker/junction/selection activity, trajectories and success by threshold after collecting data.

## Results

### Pilot experiment

Six trials were conducted using thresholds of 0.75, 1.00 and 1.20, with one trial per marker condition.

| Threshold | Marker absent | Marker present | Activation delay (marker present) | Retention rate per memory neuron |
|---|---|---|---|---|
| 0.75 | Correct | Correct | 32 ms | 31.25 Hz |
| 1.00 | Correct | Correct | 128 ms | 31.25 Hz |
| 1.20 | Correct | Incorrect | 256 ms | 0 Hz |

Five of the six trials navigated correctly. No wall contacts or timeouts were detected.

Reducing the threshold to 0.75 accelerated memory activation without causing false activation in the marker-absent trial. However, no spurious MARKER spikes occurred, so the predicted vulnerability to false activation was not tested directly.

Increasing the threshold to 1.20 resulted in recurrent memory failure. MARKER produced 16 spikes and M1 fired four times, but M2 and M3 remained inactive. Their maximum membrane potentials were approximately 1.089, below the modified threshold. Consequently, sustained memory activity was not established, resulting in an incorrect left turn despite successful marker detection.

The pilot supports the predicted relationship between firing threshold, neural excitability and recurrent memory propagation. Further repetitions are required to assess consistency.


### Full experiment

Thirty trials were conducted across five firing thresholds, with three repetitions per marker condition.

| Threshold | Marker absent success | Marker present success | Mean activation delay (marker present) | Pre-junction memory rate per neuron |
|---|---|---|---|---|
| 0.75 | 3/3 | 3/3 | 32.0 ms | 31.25 Hz |
| 0.90 | 3/3 | 3/3 | 106.7 ms | 31.25 Hz |
| 1.00 | 3/3 | 3/3 | 106.7 ms | 31.25 Hz |
| 1.05 | 3/3 | 3/3 | 117.3 ms | 15.625 Hz |
| 1.20 | 3/3 | 0/3 | 213.3 ms | 0 Hz |

Overall, 27/30 trials were successful. No timeouts or false memory activations occurred. Wall contacts were detected in all three marker-present trials at threshold 1.05, with a mean contact duration of 1.141 s. No wall contacts were detected in the remaining trials.

## Discussion and interpretation

**Threshold 0.75:** Memory activation was approximately 70% faster than the baseline. A single MARKER spike was sufficient to activate M1 because its resulting membrane potential of 0.8 exceeded the threshold. No false activation occurred, although the marker-absent trials contained no spurious MARKER spikes to trigger the predicted vulnerability.

**Threshold 0.90:** All trials succeeded, with the same mean activation delay and sustained firing frequency as the baseline. Reducing the threshold slightly did not necessarily change the observed spike timing.

**Threshold 1.00:** All trials succeeded. The memory population maintained synchronous firing at 31.25 Hz per neuron in the marker-present condition.

**Threshold 1.05:** A single recurrent input from rest produced a membrane potential of 1.04, which was insufficient to trigger an immediate spike. However, recurrent activity was maintained through alternating firing between M1 and M2/M3, reducing the firing rate of each neuron to 15.625 Hz.

This reduced the excitation received by SELECT_R, requiring additional JUNCTION spikes before direction selection. Turn initiation occurred 384–416 ms after the first junction spike, compared with 64 ms in the representative baseline trial.

Although all trials reached the correct branch, all three marker-present trials experienced front-wall contact. This demonstrates that altered neural dynamics can degrade physical navigation without reducing destination success.

**Threshold 1.20:** All marker-present trials failed. MARKER produced 16 spikes and M1 produced four spikes in each trial, but M2 and M3 remained inactive. Their maximum observed membrane potential was approximately 1.089, below the modified threshold. Persistent recurrent memory was therefore not established, resulting in incorrect left turns.

## Additional limitations

The instantaneous memory_active_at_turn metric did not adequately represent alternating memory activity at threshold 1.05. Pre-junction firing rates and raw spike traces provided a more informative measure of memory retention.

The absence of spurious MARKER spikes in marker-absent trials means that the predicted false activation vulnerability at lower thresholds was not directly demonstrated.

## Conclusion

Changing the memory firing threshold affected cue acquisition, recurrent firing frequency, direction-selection timing and navigation performance.

Three distinct memory regimes were observed: synchronous sustained activity, alternating sustained activity and failure to establish sustained activity.

A correct navigation outcome did not necessarily indicate unchanged neural behaviour or navigation quality, as demonstrated by the wall contacts at threshold 1.05.

The experiment supports the predicted relationship between firing threshold, neural excitability and recurrent memory dynamics. The finalized baseline threshold of 1.00 remains unchanged.







