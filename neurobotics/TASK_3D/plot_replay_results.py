from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='plot task 3d recordings')
    parser.add_argument('results', type=Path)
    root = parser.parse_args().results
    script = Path(__file__).resolve()
    out = script.parent / f'GRAPHS_{script.stem}'
    out.mkdir(exist_ok=True)
    data = {(m, k): pd.read_csv(root / f'maze_{m}_rep_1_{k}.csv')
            for m in 'AB' for k in ('closed_loop', 'exact_replay', 'altered_replay')}
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def pair(m, mode):
        a, b = data[m, 'closed_loop'], data[m, mode]
        if len(a) != len(b) or not np.array_equal(a.step, b.step) or not np.array_equal(a.time, b.time):
            raise ValueError('recordings are not aligned')
        return a, b

    #plot only actual physical trajectories, not replay commands
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in 'AB':
        d = data[m, 'closed_loop']
        line, = ax.plot(d.x, d.z, label=f'Maze {m}: '+('marker absent' if m=='A' else 'marker present'))
        ax.scatter(d.x.iloc[-1], d.z.iloc[-1], marker='x', color=line.get_color())
    ax.set(xlabel='World x (m)', ylabel='World z (m)', title='Recorded closed-loop trajectories')
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.legend(); ax.grid(alpha=.2)
    save(fig, '01_trajectories.png')

    #overlay exact replay commands for each maze and wheel
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
    for i,m in enumerate('AB'):
        a,b=pair(m,'exact_replay')
        for j,w in enumerate(('left','right')):
            ax=axes[i,j]; c=f'{w}_command'
            ax.step(a.time,a[c],where='post',label='Closed-loop',linewidth=2)
            ax.step(b.time,b[c],where='post',label='Exact replay',linestyle='--',linewidth=1.2)
            ax.set(title=f'Maze {m} — {w} wheel',xlabel='Time (s)',ylabel='Command (rad/s)'); ax.legend(fontsize=9)
    fig.suptitle('Exact replay reproduces wheel commands')
    save(fig,'02_exact_commands.png')

    #maximum absolute error across neurons or wheels at each timestep
    fig, axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for m in 'AB':
        a,b=pair(m,'exact_replay')
        for ax,cols,label in zip(axes,[[c for c in a if c.startswith('spikes_')],[c for c in a if c.startswith('potentials_')],['left_command','right_command']],['Spike error','Potential error (model units)','Command error (rad/s)']):
            err=np.abs(a[cols].to_numpy()-b[cols].to_numpy()).max(axis=1)
            ax.plot(a.time,err,label=f'Maze {m}',linestyle='--' if m=='B' else '-'); ax.set_ylabel(label); ax.legend()
    axes[-1].set_xlabel('Time (s)'); fig.suptitle('Exact replay: maximum absolute error per timestep')
    save(fig,'03_exact_errors.png')

    a,b=pair('B','altered_replay')
    #compare memory and decision spike rasters
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
    names=['MARKER','M1','M2','M3','JUNCTION','SELECT_L','SELECT_R']
    for ax,d,title in zip(axes,[a,b],['Original — threshold 1.0','Altered replay — threshold 1.2']):
        ax.eventplot([d.time[d[f'spikes_{n}']==1].to_numpy() for n in names],lineoffsets=np.arange(len(names)),linelengths=.7,linewidths=.7)
        ax.set_yticks(range(len(names)),names); ax.invert_yaxis(); ax.set_title(title)
    axes[-1].set_xlabel('Time (s)'); fig.suptitle('Maze B: memory and direction selection')
    save(fig,'04_memory_spikes.png')

    #focus on the junction using its first recorded spike
    junction=a.loc[a.spikes_JUNCTION==1,'time'].iloc[0]
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for ax,w in zip(axes,['left','right']):
        for d,label in [(a,'Original'),(b,'Altered replay')]:
            ax.step(d.time,d[f'{w}_command'],where='post',label=label)
        ax.axvline(junction,linestyle=':',label='First junction spike'); ax.set_ylabel(f'{w.title()} (rad/s)'); ax.legend()
    axes[-1].set(xlim=(junction-.4,junction+1.5),xlabel='Time (s)'); fig.suptitle('Maze B: opposite turn commands')
    save(fig,'05_junction_commands.png')

    #all raw sensory channels are included in the input error calculation
    raw=[f'ps{i}_raw' for i in range(8)]+[f'gs{i}_raw' for i in range(3)]
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    axes[0].plot(a.time,np.abs(a[raw].to_numpy()-b[raw].to_numpy()).max(axis=1)); axes[0].set_ylabel('Max raw sensor\ndifference')
    for d,label in [(a,'Original'),(b,'Altered replay')]:
        axes[1].step(d.time,d.right_command-d.left_command,where='post',label=label)
    axes[1].set_ylabel('Right − left\ncommand (rad/s)'); axes[1].legend()
    axes[2].plot(a.time,np.abs(a[['left_command','right_command']].to_numpy()-b[['left_command','right_command']].to_numpy()).max(axis=1)); axes[2].set_ylabel('Max command\ndifference (rad/s)'); axes[2].set_xlabel('Time (s)')
    fig.suptitle('Maze B: identical sensory inputs, different motor commands')
    save(fig,'06_feedback_disconnected.png')
    print(f'Saved six graphs to {out}')


if __name__ == '__main__':
    main()
