from pathlib import Path
import csv
import sys
from collections import defaultdict
from itertools import product
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from LIF_neuron import LIFNeuron

dt = .032
names = ['MARKER','M1','M2','M3','JUNCTION','SELECT_L','SELECT_R']
MARKER,M1,M2,M3,J,L,R = range(7)
phases = [(0,0,0,0), (0,.5,0,.5), (0,.25,.5,.75), (.75,.5,.25,0)]
graph_dir = root / f'GRAPHS_{Path(__file__).stem}'
graph_dir.mkdir(exist_ok=True)

def locate(name, controller):
    paths = [
        root.parent.parent / 'controllers' / controller / name,
        root / name
    ]

    for path in paths:
        if path.is_file():
            return path

    raise FileNotFoundError(f'copy {name} into {root}')

def load(name, controller):
    groups = defaultdict(list)
    path = locate(name, controller)
    print(f"Loading: {path}")

    with path.open(newline='') as f:
        for row in csv.DictReader(f): groups[int(row['trial_id'])].append(row)
    out=[]
    for key,rows in sorted(groups.items()):
        rows.sort(key=lambda r:int(r['sample_index']))
        assert np.allclose(np.diff([float(r['time']) for r in rows]),dt,atol=1e-6)
        r=rows[0]
        ground=np.array([[float(a[f'gs{i}_raw']) for i in range(3)] for a in rows]) if 'gs0_raw' in r else np.full((len(rows),3),846.)
        prox=np.array([[float(a[f'ps{i}_raw']) for i in (0,7,2,5)] for a in rows])
        x=np.column_stack((np.clip((846-ground)/546,0,1).mean(axis=1),np.clip((prox-67.19)/(800-67.19),0,1)))
        assert np.isfinite(x).all()
        out.append(dict(id=key,x=x,speed=float(r['target_wheel_velocity']),offset=float(r['lateral_offset']),angle=float(r['orientation_offset']),rep=int(r['repetition']),present=int(r.get('marker_present',0)),moving=np.array([a['stage']=='movement' for a in rows]),inside=np.array([int(a.get('fully_inside_junction',0)) for a in rows])))
    return out

def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(x,config,phase):
    W=np.zeros((7,7));W[M1,MARKER]=2.5
    W[1:4,1:4]=3.25;np.fill_diagonal(W[1:4,1:4],0)
    W[L,J]=3.25;W[R,J]=1;W[L,1:4]=-1.25;W[R,1:4]=.25
    if config==31: W[L,R]=W[R,L]=-2
    neurons=[LIFNeuron(tau=.1,resistance=1,threshold=1,reset_potential=0) for _ in names]
    acc=np.array([phase/4,*phases[phase]],dtype=float);enc=np.zeros(5)
    prev=np.zeros(7);rv=np.zeros(7);rs=prev.copy()
    S=np.zeros((len(x),7),dtype=np.int8);V=np.zeros((len(x),7));err=0.;mismatch=0
    for t,values in enumerate(x):
        ext=np.zeros(7);ext[MARKER]=2.25*enc[0];ext[J]=2.5*sum(enc[1:3])-4*sum(enc[3:5])
        current=W@prev+ext
        ref=rv+.32*(-rv+W@rs+ext);rs=(ref>=1).astype(int)
        for i,n in enumerate(neurons):
            s,v=n.step(float(current[i]),dt);S[t,i]=s;V[t,i]=v
        err=max(err,float(np.max(abs(V[t]-ref))));mismatch+=int(np.count_nonzero(S[t]!=rs))
        rv=np.where(rs,0,ref);prev=S[t].copy()
        acc+=.8*values;enc=(acc>=1-1e-12).astype(int);acc=np.maximum(0,acc-enc)
    return S,V,err,mismatch

def main():
    markers=load('marker_crossing_samples.csv','marker_crossing_diagnostic')
    junctions=load('junction_approach_samples.csv','junction_approach_diagnostic')
    print(f"Marker recordings: {len(markers)}")
    print(f"Junction recordings: {len(junctions)}")

    assert len(markers)==210 and len(junctions)==105
    lookup={(j['speed'],j['offset'],j['angle'],j['rep']):j for j in junctions}
    assert len(lookup)==105
    rows=[];examples={}
    for m,config,phase in product(markers,[30,31],range(4)):
        j=lookup[(m['speed'],m['offset'],m['angle'],m['rep'])]
        #retain actual sensor recordings with a synthetic white corridor interval
        gap=np.tile([0,0,0,(229-67.19)/(800-67.19),(283-67.19)/(800-67.19)],(100,1))
        start=len(m['x'])+len(gap);x=np.vstack((m['x'],gap,j['x'],np.zeros((2,5))))
        S,V,error,mismatch=run(x,config,phase)
        moving=np.flatnonzero(j['moving'])+start;lo=int(moving[0]);hi=int(moving[-1])
        js=np.flatnonzero(S[lo:hi+1,J])+lo
        first=int(js[0]) if len(js) else -1
        expected=R if m['present'] else L;wrong=L if m['present'] else R
        retained=bool(np.all(S[start-30:start,1:4]==m['present']))
        pre=int(S[:first+1 if first>=0 else hi+1,L:R+1].sum())
        #allow one timestep for transmission from the last movement sample
        correct_spikes=np.flatnonzero(S[first+1:hi+2,expected])+first+1 if first>=0 else np.array([],dtype=int)
        wrong_spikes=int(S[first+1:hi+2,wrong].sum()) if first>=0 else 0
        latency=(int(correct_spikes[0])-first)*32 if len(correct_spikes) else float('nan')
        valid=first>=0 and retained and pre==0 and len(correct_spikes)>0 and wrong_spikes==0
        rows.append(dict(config=config,phase=phase,marker_trial=m['id'],junction_trial=j['id'],marker_present=m['present'],speed=m['speed'],offset=m['offset'],angle=m['angle'],repetition=m['rep'],memory_retained=int(retained),junction_detected=int(first>=0),junction_fully_inside=int(j['inside'][first-start]) if first>=0 else -1,premature_selection_spikes=pre,correct_spikes=len(correct_spikes),wrong_spikes=wrong_spikes,latency_ms=latency,immediate=int(valid and latency==32),success=int(valid),potential_error=error,spike_mismatches=mismatch))
        if config==30 and phase==0 and m['speed']==3.14 and m['offset']==0 and m['angle']==0 and m['rep']==0: examples[m['present']]=(S,V,start,first)
    save('integrated_direction_selection_trials.csv',rows)
    perf=[]
    for c,speed in product([30,31],sorted({m['speed'] for m in markers})):
        a=[r for r in rows if r['config']==c and r['speed']==speed];d=[r for r in a if r['junction_detected']]
        perf.append(dict(config=c,speed=speed,trials=len(a),memory_pct=100*np.mean([r['memory_retained'] for r in a]),detection_pct=100*len(d)/len(a),overall_pct=100*np.mean([r['success'] for r in a]),conditional_pct=100*np.mean([r['success'] for r in d]) if d else float('nan'),immediate_pct=100*np.mean([r['immediate'] for r in d]) if d else float('nan'),premature_spikes=sum(r['premature_selection_spikes'] for r in a),wrong_spikes=sum(r['wrong_spikes'] for r in a)))
    save('integrated_direction_selection_performance.csv',perf)
    print('Completed trials:',len(rows),'Performance rows:',len(perf))
    print('Maximum potential error:',max(r['potential_error'] for r in rows),'Spike mismatches:',sum(r['spike_mismatches'] for r in rows))
    for r in perf: print(r)
    fig,ax=plt.subplots()
    for c in [30,31]:
        a=[r for r in perf if r['config']==c];ax.plot([r['speed'] for r in a],[r['overall_pct'] for r in a],marker='o',label=str(c))
    ax.set(xlabel='Recorded wheel speed (rad/s)',ylabel='Overall success (%)',ylim=(0,105));ax.legend();fig.savefig(graph_dir/'01_success.png',dpi=300,bbox_inches='tight')
    fig,axes=plt.subplots(2,1,figsize=(10,6))
    for ax,(present,(S,V,start,first)) in zip(axes,sorted(examples.items())):
        for i,name in enumerate(names):
            t=np.flatnonzero(S[:,i]);ax.scatter(t*dt,np.full(len(t),i),s=3)
        ax.axvline(start*dt,ls='--');ax.set(yticks=range(7),yticklabels=names,title=f'Marker present: {present}',xlabel='Time (s)')
    fig.tight_layout();fig.savefig(graph_dir/'02_neural_activity.png',dpi=300,bbox_inches='tight');plt.show()

if __name__=='__main__': main()
