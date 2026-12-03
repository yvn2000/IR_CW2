from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#select the full experiment results directory explicitly
parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
parser.add_argument('--uploaded', action='store_true', help='use uploaded full-run filenames ending in (1)')
args = parser.parse_args()
root = args.results
samples = pd.read_csv(root / ('time_constant_samples(1).csv' if args.uploaded else 'time_constant_samples.csv'), low_memory=False)
summary = pd.read_csv(root / ('time_constant_summary(1).csv' if args.uploaded else 'time_constant_summary.csv'))
assert len(summary) == 30, 'select the full 30-trial experiment'
script = Path(__file__).resolve()
graph_dir = script.parent / f'GRAPHS_{script.stem}'
graph_dir.mkdir(exist_ok=True)
time_constants = sorted(summary.memory_tau.unique())
positive = summary[summary.marker == 1]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(graph_dir / name, dpi=300, bbox_inches='tight')
    plt.close(fig)

#compare success separately for each marker condition
fig, ax = plt.subplots(figsize=(8, 4))
for marker in (0, 1):
    rates = summary[summary.marker == marker].groupby('memory_tau').outcome.apply(lambda x: 100 * (x == 'correct_branch').mean())
    ax.bar(np.arange(len(time_constants)) + (marker-.5)*.36, rates.reindex(time_constants), width=.36, label=['marker absent','marker present'][marker])
ax.set(xticks=range(len(time_constants)), xticklabels=time_constants, xlabel='Memory time constant (s)', ylabel='Success (%)', ylim=(0,110)); ax.legend()
save(fig,'01_success.png')

#show individual repetitions alongside group means
for name, values, ylabel in [('02_activation_delay.png', positive.first_marker_to_memory_s*1000, 'First marker-to-memory delay (ms)'), ('03_pre_junction_rate.png', positive[[f'M{i}_pre_junction_hz' for i in (1,2,3)]].mean(axis=1), 'Mean memory firing rate (Hz)')]:
    fig, ax = plt.subplots(figsize=(8,4))
    for t in time_constants:
        v=values[positive.memory_tau==t]; ax.scatter([t]*len(v),v); ax.plot([t-.003,t+.003],[v.mean()]*2, color='black')
    ax.set(xlabel='Memory time constant (s)',ylabel=ylabel,xticks=time_constants)
    save(fig,name)

#use the first marker-present repetition for each representative time constant
for t in (.1,.125,.15):
    trial=positive[positive.memory_tau==t].sort_values('repetition').iloc[0]
    d=samples[samples.trial==trial.trial]
    fig, ax=plt.subplots(figsize=(9,4))
    for n in ('M1','M2','M3'): ax.plot(d.time,d[f'potentials_{n}'],label=n,alpha=.8)
    ax.axhline(1.,linestyle='--',label='threshold'); ax.set(xlim=(1.5,4),xlabel='Time (s)',ylabel='Pre-reset potential',title=f'Tau {t:g} s, trial {trial.trial}'); ax.legend()
    save(fig,f'04_potential_{t:.3f}.png')
    fig,ax=plt.subplots(figsize=(9,4))
    names=['MARKER','M1','M2','M3','JUNCTION','SELECT_L','SELECT_R','TURN_L','TURN_R']
    for i,n in enumerate(names): ax.eventplot(d.loc[d[f'spikes_{n}']==1,'time'],lineoffsets=i,linelengths=.7)
    ax.set(yticks=range(len(names)),yticklabels=names,xlabel='Time (s)',title=f'Tau {t:g} s, trial {trial.trial}'); ax.invert_yaxis()
    save(fig,f'05_spikes_{t:.3f}.png')

#plot all marker-present trajectories and measured contact locations
fig,ax=plt.subplots(figsize=(8,6))
for t in time_constants:
    for j,(_,d) in enumerate(samples[(samples.marker==1)&(samples.memory_tau==t)].groupby('trial')):
        line,=ax.plot(d.x,-d.z,label=str(t) if j==0 else None,alpha=.65)
        c=d[d.wall_contact==1]; ax.scatter(c.x,-c.z,s=9,marker='x',color=line.get_color())
ax.set(xlabel='World x (m)',ylabel='World -z (m)',aspect='equal',title='Marker-present trajectories (crosses: wall-contact samples)'); ax.legend(title='Tau (s)')
save(fig,'06_trajectories.png')
print(f'Saved graphs to {graph_dir}')
print(summary.groupby(['memory_tau','marker']).outcome.value_counts().to_string())
