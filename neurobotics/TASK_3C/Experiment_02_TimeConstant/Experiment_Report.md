# Task 3.C — Experiment 02: Membrane time constant

## Aim
Investigate how changing tau of M1, M2 and M3 affects cue acquisition, recurrent activity and navigation, not controller optimization.

LIF update: V_next = (1-dt/tau)*V + (dt/tau)*R*I. With dt=0.032 s, R=1 and threshold=1, single MARKER and recurrent inputs from rest produce 0.08/tau and 0.104/tau respectively. Immediate activation boundaries are 0.080 and 0.104 s. Smaller tau increases immediate response but accelerates leakage.

## Pre-experiment predictions
| Tau (s) | Neural prediction | Behavioural prediction |
|---|---|---|
| 0.050 | Single MARKER and recurrent inputs exceed threshold; fast leakage | Fast acquisition; false right turn possible if spurious MARKER spikes occur |
| 0.075 | Single MARKER and recurrent inputs exceed threshold | Likely correct turns; false activation vulnerability |
| 0.100 | Baseline sustained memory | Correct turns expected |
| 0.125 | Single recurrent input insufficient from rest; altered firing or failed recruitment possible | Delayed right turn, contact or wrong left turn possible |
| 0.150 | Weaker immediate response but slower leakage; possible failed recruitment or reduced rate | Risk of delayed or incorrect selection with marker present |

Predictions are conditional: slower leakage may compensate for weaker input; false activation requires input. Single-spike boundaries do not determine complete network behaviour.

## Variables
**Independent:** common tau of M1, M2 and M3 only. Marker presence is a crossed condition.

**Controlled:** all thresholds 1; R=1; reset=0; other tau 0.1 s except timers 0.3 s; all weights, normalization and 25 Hz encoding unchanged; avoidance inhibition -0.375; six-step decoder; reference 31.25 Hz; wheel limit 6.28 rad/s; timestep 32 ms; same world, pose and fresh neural state. No retuning.

**Dependent:** marker and memory spike counts, first activation times, retention and pre-junction firing rates, selection and turn activity, branch outcome, duration, path length, clearance and detected contacts. Record raw sensors, potentials, spikes and motor commands.

## Methodology
Reuse threshold supervisor harness. Restore translation [0.007,0,0.35], rotation [-0.5,0.5,0.5,2.09], marker position and physics; settle 32 steps. Instantiate fresh finalized SNN and replace only three memory neurons with chosen tau. Supervisor data are for observation and termination only.

Pilot: baseline, 0.050 and 0.150 s, one repetition per maze (6 trials). Full: all five values, three repetitions per maze (30 trials). Fixed order, no added random seed control. Repeat baseline for within-experiment reference. Stop at |x| >= 0.36 m within branch corridor (-0.212401 < z < -0.107401), or 937 steps (29.984 s). Correct branch negative x without marker, positive x with marker. Save samples, summary and configuration JSON under RESULTS/<run_id>.

## Results
### Pilot experiment

Six trials were conducted using membrane time constants of 0.050, 0.100 and 0.150 s, with one trial per marker condition.

| Tau (s) | Marker absent | Marker present | Activation delay (marker present) | Pre-junction memory rate |
|---|---|---|---|---|
| 0.050 | Correct | Correct | 32 ms | 31.25 Hz |
| 0.100 | Correct | Correct | 96 ms | 31.25 Hz |
| 0.150 | Correct | Incorrect | 256 ms | 0 Hz |

Five of the six trials succeeded, with no detected wall contacts or timeouts.

Reducing tau to 0.050 s accelerated memory activation while maintaining correct navigation. No false memory activation occurred, although the marker-absent trial contained no spurious MARKER spikes.

Increasing tau to 0.150 s caused memory failure. MARKER produced 16 spikes and M1 fired four times, but M2 and M3 remained inactive. Their maximum membrane potentials were approximately 0.804, below the firing threshold of 1.0.

As a result, the memory population failed to establish sustained activity, causing an incorrect left turn despite successful marker detection.

The pilot results support the initial predictions. Further repetitions are required to assess consistency.

## Full experiment results

Thirty trials were conducted, with three repetitions per marker condition for each membrane time constant.

| Tau (s) | Marker absent | Marker present | Mean activation delay | Pre-junction memory rate (marker present) |
|---|---|---|---|---|
| 0.050 | 3/3 | 3/3 | 32 ms | 31.25 Hz |
| 0.075 | 3/3 | 3/3 | 32 ms | 31.25 Hz |
| 0.100 | 3/3 | 3/3 | 106.7 ms | 31.25 Hz |
| 0.125 | 3/3 | 0/3 | 192 ms | 0 Hz |
| 0.150 | 3/3 | 0/3 | 234.7 ms | 0 Hz |

Overall, 24 of the 30 trials succeeded. All six failures occurred in the marker-present condition. One wall contact episode lasting 32 ms was detected, and no trials timed out.

## Discussion and interpretation

Reducing the membrane time constant allowed the memory neurons to respond more quickly to incoming spikes. Both 0.050 and 0.075 s achieved faster memory activation than the baseline while maintaining correct navigation.

However, lower time constants also allow an isolated MARKER spike to activate memory. This increases vulnerability to false activation, although no false memory activation was observed during these trials.

Increasing the time constant to 0.125 and 0.150 s prevented sustained memory activity. M1 fired occasionally, but M2 and M3 remained inactive because their membrane potentials never reached the firing threshold.

The marker detector continued to produce spikes, demonstrating that the failures were caused by unsuccessful memory formation rather than unsuccessful marker detection.

Without sustained memory activity at the junction, the robot incorrectly selected the left branch.

The results support the initial predictions and demonstrate the importance of the membrane time constant in recurrent neural memory.

## Limitations

Only the three memory neurons were manipulated. The results therefore describe the sensitivity of the memory circuit rather than the entire SNN.

Three repetitions per condition provide limited evidence of robustness. The absence of false activation at lower time constants does not establish resistance to spurious marker signals.

## Conclusion

The membrane time constant influences both memory activation speed and the ability to sustain recurrent neural activity. Lower values accelerated activation, while higher values caused memory failure and incorrect navigation.

The original time constant of 0.100 s remains unchanged in the finalized controller. This experiment was conducted to investigate parameter sensitivity rather than optimize performance.

