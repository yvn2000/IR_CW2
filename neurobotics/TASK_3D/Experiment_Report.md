# Task 3.D — Open-loop replay

## Aim
Compare neural activity and calculated motor commands during closed-loop navigation and replay of the same sensory sequence. Demonstrate that replay removes the causal influence of motor commands on future sensory inputs.

## Predictions
Exact replay should reproduce the original spikes, membrane potentials and wheel commands because the network is deterministic and starts from the same state. With memory threshold 1.20, the marker-present replay is expected to lose sustained memory and select left despite receiving the original right-branch sensory sequence. The marker-absent replay is expected to remain unchanged if memory stays inactive.

## Variables
Replay condition: live closed-loop, exact replay, or altered replay (only M1–M3 threshold changed to 1.20). Both maze configurations are tested. All other parameters remain at the finalized baseline, including 32 ms timestep, six-step decoder and -0.375 avoidance inhibition. Record raw sensors, encoded spikes, neural potentials, currents, selection and calculated wheel commands.

## Methodology
Use a separate Webots supervisor controller. Restore the established starting pose and marker condition, reset physics, settle for 32 steps and instantiate a fresh SNN. Record one closed-loop trial per maze until the established diagnostic endpoint or 937 steps. Replay successful recordings from their saved CSV files, starting with a fresh network each time. Keep applied wheel commands at zero throughout replay; do not read live sensors into the SNN. Compare corresponding samples, spike mismatches, maximum numerical errors, wheel-command RMSE and selected direction. Save recordings, replay traces and summary in a unique RESULTS directory. No controller retuning is performed.

## Results

Two successful closed-loop navigation trials were recorded, followed by exact and altered replay for each maze.

| Maze | Closed-loop selection | Exact replay | Altered replay |
|---|---|---|---|
| A — Marker absent | Left | Left | Left |
| B — Marker present | Right | Right | Left |

Maze A contained 498 recorded timesteps (15.936 s), while Maze B contained 491 timesteps (15.712 s).

### Exact replay

Both exact replay experiments reproduced the original normalized inputs, sensory spikes, neural spikes, membrane potentials, synaptic currents and calculated wheel commands without any numerical differences.

The actual applied wheel velocities remained zero throughout replay.

### Altered replay

Increasing the memory firing threshold from 1.0 to 1.2 produced no differences in Maze A because the memory neurons remained inactive.

In Maze B, MARKER produced 16 spikes in both the original recording and altered replay. However, sustained memory activity was lost.

| Neuron | Original spikes | Altered replay spikes |
|---|---|---|
| MARKER | 16 | 16 |
| M1 | 433 | 4 |
| M2 | 433 | 0 |
| M3 | 433 | 0 |

The altered network selected the left turn instead of the right turn, despite receiving identical sensory inputs.

The first difference in wheel commands occurred at 8.832 s. The maximum command difference was 6.28 rad/s for each wheel, with RMSE values of 1.344 rad/s for the left wheel and 1.274 rad/s for the right wheel.

## Discussion and interpretation

Exact replay demonstrates that the deterministic SNN reproduces its neural activity and motor commands when initialized identically and supplied with the same sensory sequence.

However, this does not mean that sensory feedback is unnecessary for autonomous navigation.

During closed-loop navigation, motor commands change the robot's position and orientation, influencing subsequent sensory readings.

During open-loop replay, sensory readings are predetermined. The altered network commanded a left turn while continuing to receive sensory readings recorded during the original right-turn journey.

This demonstrates the causal distinction between closed-loop interaction and open-loop sensory processing.

## Limitations

Only one successful recording from each maze was used. The results demonstrate reproducibility for these particular sensory sequences rather than general robustness.

Replay does not evaluate physical navigation performance because the calculated motor commands are not applied.

The altered replay changes the memory threshold to illustrate the absence of feedback. Its neural differences are caused by the parameter manipulation, not by disconnecting feedback alone.

## Conclusion

The exact replay reproduced the original neural dynamics and motor commands without differences.

The altered replay demonstrated that different motor commands cannot influence a predetermined sensory sequence.

Together, these experiments demonstrate the distinction between deterministic neural processing and closed-loop interaction with the environment.

The finalized SNN remains unchanged.