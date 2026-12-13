from pathlib import Path
import sys
import csv
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from LIF_neuron import LIFNeuron

DT = 0.032
OUT = Path(__file__).resolve().parent / ('GRAPHS_' + Path(__file__).stem)
OUT.mkdir(exist_ok=True)

#use the final neuron parameters and a controlled current sequence
neuron = LIFNeuron(tau=0.1, resistance=1.0, threshold=1.0, reset_potential=0.0)
rows = []
for k in range(100):
    current = 0.8 if k < 20 else 0.0 if k < 40 else 2.0 if k < 80 else 0.0
    spike, before = neuron.step(current, DT)
    rows.append(((k+1)*DT, current, before, neuron.membrane_potential, spike))

assert not any(r[4] for r in rows[:40])
assert any(r[4] for r in rows[40:80])
assert all(r[3] == 0 for r in rows if r[4])
assert rows[39][3] < rows[19][3]
with (OUT / 'lif_trace.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['time_s','input_current','potential_before_reset','potential_after_reset','spike'])
    writer.writerows(rows)

t, current, before, after, spikes = zip(*rows)
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), constrained_layout=True)
axes[0].stairs(current, [k*DT for k in range(101)])
axes[0].set_ylabel('Input current (model units)')
#join threshold crossing and reset at the same simulation time
trace_t, trace_v = [0.0], [0.0]
for time, v_before, v_after, spike in zip(t, before, after, spikes):
    trace_t.append(time)
    trace_v.append(v_before)
    if spike:
        trace_t.append(time)
        trace_v.append(v_after)
axes[1].plot(trace_t, trace_v, linewidth=1.8, label='Membrane potential')
axes[1].axhline(1, linestyle='--', label='Threshold = 1')
axes[1].set_ylabel('Membrane potential')
axes[1].legend(loc='upper left', fontsize=9)
axes[2].vlines([x for x,s in zip(t,spikes) if s], 0, 1)
axes[2].set(yticks=[0,1], ylim=(-0.1,1.15), ylabel='Spike', xlabel='Simulation time (s)')
for ax in axes:
    for boundary in (20*DT,40*DT,80*DT):
        ax.axvline(boundary, linestyle=':', alpha=0.4)
    ax.grid(alpha=0.2)
    ax.set_xlim(0,100*DT)
fig.suptitle('LIF response to controlled input current (32 ms timestep)')
fig.savefig(OUT / '01_lif_dynamics.png', dpi=250)
plt.close(fig)
print(f'Subthreshold spikes: {sum(spikes[:20])}')
print(f'Potential before leakage: {after[19]:.6f}; after leakage: {after[39]:.6f}')
print(f'Suprathreshold spikes: {sum(spikes[40:80])}')
print(f'Output: {OUT}')

#show a short firing interval for the presentation
fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
ax.plot(trace_t, trace_v, linewidth=2)
ax.axhline(1, linestyle='--', label='Threshold = 1')
ax.set(xlim=(1.28, 1.60), ylim=(0, 1.35), xlabel='Simulation time (s)', ylabel='Membrane potential', title='LIF firing and reset (constant input = 2)')
ax.vlines([x for x, spike in zip(t, spikes) if spike and 1.28 < x <= 1.60], 1.0752, 1.25, label='Spike')
ax.legend(loc='upper left')
fig.savefig(OUT / '02_lif_firing_detail.png', dpi=250)
plt.close(fig)
