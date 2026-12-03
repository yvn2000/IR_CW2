from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#select the full experiment results directory explicitly
parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
args = parser.parse_args()
root = args.results
samples = pd.read_csv(root / 'threshold_samples.csv', low_memory=False)
summary = pd.read_csv(root / 'threshold_summary.csv')
assert len(summary) == 30, 'select the full 30-trial experiment'
script = Path(__file__).resolve()
graph_dir = script.parent / f'GRAPHS_{script.stem}'
graph_dir.mkdir(exist_ok=True)
thresholds = sorted(summary.threshold.unique())
positive = summary[summary.marker == 1]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(graph_dir / name, dpi=300, bbox_inches='tight')
    plt.close(fig)

#compare success separately for each marker condition
fig, ax = plt.subplots(figsize=(8, 4))
for marker in (0, 1):
    rates = summary[summary.marker == marker].groupby('threshold').outcome.apply(lambda x: 100 * (x == 'correct_branch').mean())
    ax.bar(np.arange(len(thresholds)) + (marker-.5)*.36, rates.reindex(thresholds), width=.36, label=['marker absent','marker present'][marker])
ax.set(xticks=range(len(thresholds)), xticklabels=thresholds, xlabel='Memory threshold', ylabel='Success (%)', ylim=(0,110)); ax.legend()
save(fig,'01_success.png')

#show individual repetitions alongside group means
for name, values, ylabel in [('02_activation_delay.png', positive.first_marker_to_memory_s*1000, 'First marker-to-memory delay (ms)'), ('03_pre_junction_rate.png', positive[[f'M{i}_pre_junction_hz' for i in (1,2,3)]].mean(axis=1), 'Mean memory firing rate (Hz)')]:
    fig, ax = plt.subplots(figsize=(8,4))
    for t in thresholds:
        v=values[positive.threshold==t]; ax.scatter([t]*len(v),v); ax.plot([t-.015,t+.015],[v.mean()]*2, color='black')
    ax.set(xlabel='Memory threshold',ylabel=ylabel,xticks=thresholds)
    save(fig,name)

#use the first marker-present repetition for each representative threshold
for t in (1.,1.05,1.2):
    trial=positive[positive.threshold==t].sort_values('repetition').iloc[0]
    d=samples[samples.trial==trial.trial]
    fig, ax=plt.subplots(figsize=(9,4))
    for n in ('M1','M2','M3'): ax.plot(d.time,d[f'potentials_{n}'],label=n,alpha=.8)
    ax.axhline(t,linestyle='--',label='threshold'); ax.set(xlim=(1.5,4),xlabel='Time (s)',ylabel='Pre-reset potential',title=f'Threshold {t:g}, trial {trial.trial}'); ax.legend()
    save(fig,f'04_potential_{t:.2f}.png')
    fig,ax=plt.subplots(figsize=(9,4))
    names=['MARKER','M1','M2','M3','JUNCTION','SELECT_L','SELECT_R','TURN_L','TURN_R']
    for i,n in enumerate(names): ax.eventplot(d.loc[d[f'spikes_{n}']==1,'time'],lineoffsets=i,linelengths=.7)
    ax.set(yticks=range(len(names)),yticklabels=names,xlabel='Time (s)',title=f'Threshold {t:g}, trial {trial.trial}'); ax.invert_yaxis()
    save(fig,f'05_spikes_{t:.2f}.png')

#plot all marker-present trajectories and measured contact locations
fig,ax=plt.subplots(figsize=(8,6))
for t in thresholds:
    for j,(_,d) in enumerate(samples[(samples.marker==1)&(samples.threshold==t)].groupby('trial')):
        line,=ax.plot(d.x,-d.z,label=str(t) if j==0 else None,alpha=.65)
        c=d[d.wall_contact==1]; ax.scatter(c.x,-c.z,s=9,marker='x',color=line.get_color())
ax.set(xlabel='World x (m)',ylabel='World -z (m)',aspect='equal',title='Marker-present trajectories (crosses: wall-contact samples)'); ax.legend(title='Threshold')
save(fig,'06_trajectories.png')
print(f'Saved graphs to {graph_dir}')
print(summary.groupby(['threshold','marker']).outcome.value_counts().to_string())
