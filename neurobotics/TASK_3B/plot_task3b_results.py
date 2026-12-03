from pathlib import Path
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    parser = argparse.ArgumentParser(description='plot closed-loop task 3b evidence')
    parser.add_argument('results', type=Path, help='folder containing the two closed-loop csv files')
    root = parser.parse_args().results.resolve()
    print("Task 3.B plotting script — version 3 (updated axes and maze geometry)")
    script = Path(__file__).resolve()
    out = script.parent / f'GRAPHS_{script.stem}'
    out.mkdir(exist_ok=True)
    print(f"Running: {script}")
    print(f"Output: {out}")
    data = {m: pd.read_csv(root / f'maze_{m}_rep_1_closed_loop.csv') for m in 'AB'}
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    names = ['MARKER', 'M1', 'M2', 'M3', 'JUNCTION', 'SELECT_L', 'SELECT_R', 'TURN_L', 'TURN_R']

    titles = {'A': 'Maze A — marker absent', 'B': 'Maze B — marker present'}
    colors = {'A': 'C0', 'B': 'C1'}
    #wall centers and sizes in x and z from the supplied webots world
    walls = [(-.002842,-.432401,.9,.03), (-.002842,-.242401,.9,.06),
             (-.432842,-.002401,.03,.9), (.437158,-.002401,.03,.9),
             (.087,.181,.05,.5), (-.07,.173,.05,.5),
             (-.002842,.437599,.9,.03), (-.244,-.082401,.4,.05),
             (.261,-.082401,.4,.05)]

    def common_limits(columns, relative=False):
        #derive shared limits from both recordings without clipping data
        values = []
        for d in data.values():
            if relative:
                t = d.time - first(d, 'JUNCTION')
                d = d.loc[t.between(-.4, 1.5)]
            values.extend(d[columns].to_numpy().ravel())
        lo, hi = min(min(values), 1), max(max(values), 1)
        pad = max(.1, .05*(hi-lo))
        return lo-pad, hi+pad

    def save(fig, name):
        fig.tight_layout()
        target = out / name
        fig.savefig(target, dpi=300, bbox_inches='tight')
        plt.close(fig)
        info = target.stat()
        modified = datetime.fromtimestamp(info.st_mtime).isoformat(sep=' ', timespec='seconds')
        print(f'Saved {target.name} | modified: {modified} | {info.st_size:,} bytes', flush=True)

    def first(d, name):
        return d.loc[d['spikes_'+name] == 1, 'time'].iloc[0]

    def raster(ax, d, neurons):
        #each vertical mark represents one recorded spike
        ax.eventplot([d.time[d['spikes_'+n] == 1].to_numpy() for n in neurons],
                     lineoffsets=np.arange(len(neurons)), linelengths=.7, linewidths=.65)
        ax.set_yticks(range(len(neurons)), neurons)
        ax.set_ylim(len(neurons)-.5, -.5)

    def maze_background(ax, marker=False):
        #convert world z to forward coordinate -z for every rectangle
        for x,z,w,h in walls:
            ax.add_patch(Rectangle((x-w/2,-z-h/2),w,h,facecolor='0.85',edgecolor='0.45',linewidth=.7,zorder=0))
        if marker:
            #marker footprint from the world file, visible only in maze b
            ax.add_patch(Rectangle((.01-.11/2,-.193-.08/2),.11,.08,
                                   facecolor='0.2',alpha=.35,label='Black marker (B only)',zorder=1))
        ax.set(xlabel='World x (m)', ylabel='Forward coordinate −z (m)',
               xlim=(-.48,.48), ylim=(-.48,.48))
        ax.set_aspect('equal'); ax.grid(alpha=.15)

    def trajectory(ax, d, m):
        line, = ax.plot(d.x, -d.z, color=colors[m], label=titles[m],
                        linestyle='--' if m=='B' else '-',zorder=3)
        ax.scatter(d.x.iloc[0], -d.z.iloc[0], marker='o', facecolors='none',edgecolors=line.get_color(),zorder=4)
        ax.scatter(d.x.iloc[-1], -d.z.iloc[-1], marker='x', color=line.get_color(),zorder=4)

    potential_limits = common_limits(['potentials_MARKER','potentials_M1'])
    selection_limits = common_limits(['potentials_SELECT_L','potentials_SELECT_R'], relative=True)
    wheel_limits = (-6.5,6.5)
    time_limits = (0,max(d.time.iloc[-1] for d in data.values())+.1)

    for m,d in data.items():
        #all time panels share the recorded simulation clock
        j = first(d, 'JUNCTION')
        fig = plt.figure(figsize=(13, 12))
        gs = fig.add_gridspec(6, 2, width_ratios=[3.4,1.4], height_ratios=[1,1,1,2,1.2,1])
        axes = []
        for i in range(6):
            axes.append(fig.add_subplot(gs[i,0], sharex=axes[0] if axes else None))
        axes[0].plot(d.time,d.normalized_GROUND,label='Ground (inverted, averaged)')
        axes[0].set_ylim(-.03,1.03); axes[0].set_ylabel('Ground [0–1]'); axes[0].legend(loc='upper right',fontsize=9)
        for n in (0,7,2,5):
            axes[1].plot(d.time,d[f'normalized_PS{n}'],label=f'PS{n}')
        axes[1].set_ylim(-.03,1.03); axes[1].set_ylabel('Proximity [0–1]'); axes[1].legend(ncol=4,fontsize=9)
        for n in ('MARKER','M1'):
            axes[2].plot(d.time,d['potentials_'+n],label=n,linewidth=.8)
        axes[2].axhline(1,linestyle=':',label='Threshold'); axes[2].set_ylim(potential_limits); axes[2].set_ylabel('Pre-reset potential\n(model units)'); axes[2].legend(ncol=3,fontsize=9)
        raster(axes[3],d,names)
        for w in ('left','right'):
            axes[4].step(d.time,d[w+'_command'],where='post',label=w.title())
        axes[4].set_ylim(wheel_limits); axes[4].set_ylabel('Wheel command\n(rad/s)'); axes[4].legend(fontsize=9)
        axes[5].plot(d.time,d.x,label='x'); axes[5].plot(d.time,d.z,label='z'); axes[5].set(ylabel='Position (m)',xlabel='Simulation time (s)'); axes[5].legend(fontsize=9)
        for ax in axes:
            ax.axvline(j,color='0.4',linestyle='--',linewidth=.9); ax.grid(axis='x',alpha=.15)
        axes[0].set_xlim(time_limits)
        for ax in axes[:-1]: ax.tick_params(labelbottom=False)
        ax=fig.add_subplot(gs[1:4,1]); maze_background(ax, marker=m=='B'); trajectory(ax,d,m); ax.set_title('Measured path\n○ start / × diagnostic endpoint',fontsize=10)
        direction='left' if m=='A' else 'right'
        distance=np.hypot(d.x.diff(),d.z.diff()).sum()
        ax=fig.add_subplot(gs[4:,1]); ax.axis('off'); ax.text(0,.95,f'Correct {direction} branch\nDuration: {d.time.iloc[-1]:.3f} s\nPlanar path: {distance:.3f} m\nFirst junction spike: {j:.3f} s\nDashed line: first junction spike\nDiagnostic endpoint, not Task 4',va='top',fontsize=10,linespacing=1.5)
        fig.suptitle(f'{titles[m]} — closed-loop sensory, neural and behavioural evidence',fontsize=16)
        save(fig,f'0{1 if m=="A" else 2}_maze_{m}_synchronized.png')

    fig,axes=plt.subplots(2,2,figsize=(12,6),sharex=True)
    for i,(m,d) in enumerate(data.items()):
        axes[0,i].plot(d.time,d.normalized_GROUND); axes[0,i].set(title=titles[m],ylabel='Ground [0–1]',ylim=(-.03,1.03),xlim=time_limits)
        raster(axes[1,i],d,['MARKER','M1','M2','M3']); axes[1,i].set_xlabel('Time (s)')
        for ax in axes[:,i]: ax.axvline(first(d,'JUNCTION'),color='0.4',linestyle='--')
    axes[1,1].annotate('Memory retained after marker disappears',xy=(5.5,1),xytext=(.98,.95),textcoords='axes fraction',ha='right',va='top',fontsize=9,arrowprops={'arrowstyle':'->'},bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
    fig.suptitle('Cue retention: dashed line marks first junction spike')
    save(fig,'03_memory_comparison.png')

    fig,axes=plt.subplots(3,2,figsize=(12,8),sharex='col')
    for i,(m,d) in enumerate(data.items()):
        j=first(d,'JUNCTION'); d=d.copy(); d.time-=j
        for n in ('SELECT_L','SELECT_R'):
            axes[0,i].plot(d.time,d['potentials_'+n],label=n)
        axes[0,i].axhline(1,linestyle=':',color='0.35',label='Firing threshold'); axes[0,i].set(title=titles[m],ylabel='Pre-reset potential (model units)',ylim=selection_limits); axes[0,i].legend(fontsize=9)
        raster(axes[1,i],d,['JUNCTION','SELECT_L','SELECT_R','TURN_L','TURN_R'])
        for w in ('left','right'): axes[2,i].step(d.time,d[w+'_command'],where='post',label=w.title())
        axes[2,i].set(xlabel='Time relative to first junction spike (s)',ylabel='Command (rad/s)',xlim=(-.4,1.5),ylim=wheel_limits); axes[2,i].legend(fontsize=9)
        for ax in axes[:,i]: ax.axvline(0,color='0.4',linestyle='--')
    fig.suptitle('Neural direction selection and resulting wheel commands')
    save(fig,'04_direction_selection.png')

    fig,ax=plt.subplots(figsize=(9,6))
    maze_background(ax, marker=True)
    for m,d in data.items(): trajectory(ax,d,m)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=1); ax.set_title('Measured closed-loop paths\n○ start / × diagnostic endpoint')
    save(fig,'05_navigation_trajectories.png')
    for m,d in data.items():
        print(f'Maze {m}: {len(d)} samples, {d.time.iloc[-1]:.3f} s, junction {first(d,"JUNCTION"):.3f} s, memory spikes {[int(d["spikes_"+n].sum()) for n in ("M1","M2","M3")]}')
    print(f'Saved five figures to {out}')


if __name__ == '__main__':
    main()
