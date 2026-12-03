from pathlib import Path
from itertools import product
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from LIF_neuron import LIFNeuron

dt = 0.032
baseline = 100
steps = 180
graph_dir = root / f'GRAPHS_{Path(__file__).stem}'
graph_dir.mkdir(exist_ok=True)

#controlled input spikes rather than a complete memory circuit
patterns = {'none': [], 'single': [0], 'pair': [0, 3],
            'sparse': list(range(0, 40, 8)),
            'moderate': list(range(0, 40, 3)),
            'dense': list(range(40)),
            'irregular': [0, 2, 7, 8, 15, 23, 24, 39]}
configs = list(product([3.25, 3.5], [.5, .75, 1.0],
                       [1., 1.25], [.25, .5, .75], [0., 2.]))

#test all memory states and junction patterns
scenarios = []
for memory, (name, offsets) in product([0, 1], patterns.items()):
    for shift in [0, 1, 2, 3]:
        j = np.zeros(steps, dtype=int)
        start = baseline + shift
        j[np.array(offsets, dtype=int) + start] = 1
        m = np.full((steps, 3), memory, dtype=int)
        scenarios.append((name, memory, shift, 'intact', j, m, start))

#stress tests remove memory spikes around the junction event
for name in ['single', 'irregular', 'dense']:
    for dropped, duration, shift in product([1, 2, 3], [1, 2, 4], [0, 1, 2, 3]):
        start = baseline + shift
        j = np.zeros(steps, dtype=int)
        j[np.array(patterns[name]) + start] = 1
        m = np.ones((steps, 3), dtype=int)
        m[start:start+duration, :dropped] = 0
        scenarios.append((name, 1, shift, f'drop_{dropped}_{duration}', j, m, start))


def simulate(config, j, m):
    jl, jr, ml, mr, g = config
    neurons = [LIFNeuron(tau=.1, resistance=1., threshold=1., reset_potential=0.) for _ in range(2)]
    spikes = np.zeros((steps, 2), dtype=int)
    potentials = np.zeros((steps, 2))
    reference = np.zeros(2)
    error = 0.
    for t in range(steps):
        js = j[t-1] if t else 0
        ms = m[t-1].sum() if t else 0
        prev = spikes[t-1] if t else np.zeros(2)
        currents = [jl*js-ml*ms-g*prev[1], jr*js+mr*ms-g*prev[0]]
        for k in range(2):
            s, v = neurons[k].step(float(currents[k]), dt)
            expected = reference[k]+dt/.1*(-reference[k]+currents[k])
            fired = int(expected >= 1.)
            error = max(error, abs(v-expected))
            assert s == fired
            reference[k] = 0. if fired else expected
            spikes[t,k] = s
            potentials[t,k] = v
    assert error < 1e-9
    return spikes, potentials, error

rows = []
performance = []
for cid, config in enumerate(configs):
    group = []
    for name, memory, shift, stress, j, m, start in scenarios:
        s, v, error = simulate(config, j, m)
        expected = -1 if name == 'none' else memory
        counts = s.sum(axis=0)
        premature = int(s[:start+1].sum())
        if expected == -1:
            correct = int(counts.sum() == 0)
            wrong = int(counts.sum())
            latency = float('nan')
        else:
            hits = np.flatnonzero(s[start+1:, expected])
            latency = (hits[0]+1)*dt if len(hits) else float('nan')
            wrong = int(counts[1-expected])
            correct = int(len(hits)>0 and wrong==0 and premature==0)
        row = dict(config=cid, junction_left=config[0], junction_right=config[1],
                   memory_left_inhibition=config[2], memory_right_excitation=config[3],
                   competition=config[4], pattern=name, memory=memory, shift=shift,
                   stress=stress, expected=expected, correct=correct,
                   left_spikes=int(counts[0]), right_spikes=int(counts[1]),
                   wrong_spikes=wrong, premature_spikes=premature,
                   latency_ms=latency*1000, potential_error=error)
        rows.append(row)
        group.append(row)
    intact = [r for r in group if r['stress']=='intact']
    stress_rows = [r for r in group if r['stress']!='intact']
    positive = [r for r in intact if r['expected']>=0]
    latencies = [r['latency_ms'] for r in positive if np.isfinite(r['latency_ms'])]
    performance.append(dict(config=cid, junction_left=config[0], junction_right=config[1],
        memory_left_inhibition=config[2], memory_right_excitation=config[3], competition=config[4],
        intact_correct_pct=100*np.mean([r['correct'] for r in intact]),
        single_correct_pct=100*np.mean([r['correct'] for r in intact if r['pattern']=='single']),
        silent_correct_pct=100*np.mean([r['correct'] for r in intact if r['pattern']=='none']),
        immediate_pct=100*np.mean([r['correct'] and r['latency_ms']<=32.000001 for r in positive]),
        worst_latency_ms=max(latencies, default=float('nan')),
        intact_wrong_spikes=sum(r['wrong_spikes'] for r in intact),
        stress_correct_pct=100*np.mean([r['correct'] for r in stress_rows]),
        stress_wrong_spikes=sum(r['wrong_spikes'] for r in stress_rows)))

performance.sort(key=lambda r: (-r['intact_correct_pct'], -r['immediate_pct'], -r['stress_correct_pct'], r['intact_wrong_spikes'], r['competition']))

def save_csv(name, data):
    with (root/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

save_csv('direction_selection_trials.csv', rows)
save_csv('direction_selection_performance.csv', performance)
print('Configurations:', len(configs))
print('Scenarios per configuration:', len(scenarios))
print('Completed trials:', len(rows))
print('Maximum potential error:', max(r['potential_error'] for r in rows))
print('Perfect intact configurations:', sum(r['intact_correct_pct']==100 for r in performance))
print('Perfect immediate configurations:', sum(r['intact_correct_pct']==100 and r['immediate_pct']==100 for r in performance))
print('Top 10 configurations:')
for r in performance[:10]:
    print(r)

fig, ax = plt.subplots(figsize=(10, 6))
top = performance[:10]
x = np.arange(len(top))
ax.bar(x-.2, [r['intact_correct_pct'] for r in top], .4, label='Intact')
ax.bar(x+.2, [r['stress_correct_pct'] for r in top], .4, label='Memory interruption')
ax.set_xticks(x, [str(r['config']) for r in top])
ax.set_xlabel('Configuration ID')
ax.set_ylabel('Correct selection (%)')
ax.set_ylim(0, 105)
ax.legend()
fig.tight_layout()
fig.savefig(graph_dir/'01_selection_accuracy.png', dpi=300, bbox_inches='tight')

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, memory in zip(axes, [0, 1]):
    scenario = next(r for r in scenarios if r[0]=='single' and r[1]==memory and r[2]==0 and r[3]=='intact')
    _, _, _, _, j, m, start = scenario
    s, v, _ = simulate(configs[top[0]['config']], j, m)
    times = (np.arange(steps)-start)*dt*1000
    ax.plot(times, v[:,0], label='SELECT_L')
    ax.plot(times, v[:,1], label='SELECT_R')
    ax.axhline(1, linestyle=':')
    ax.axvline(0, linestyle='--')
    ax.set_xlim(-160, 480)
    ax.set_ylabel('Potential')
    ax.set_title(f'Memory active: {bool(memory)}')
    ax.legend()
axes[-1].set_xlabel('Time relative to junction spike (ms)')
fig.tight_layout()
fig.savefig(graph_dir/'02_single_spike_response.png', dpi=300, bbox_inches='tight')
plt.show()
