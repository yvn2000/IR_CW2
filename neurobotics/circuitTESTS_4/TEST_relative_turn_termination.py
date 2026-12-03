from pathlib import Path
from itertools import product
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from LIF_neuron import LIFNeuron

dt = .032
configs = np.array(list(product([.5,1,1.5,2],[.5,1,1.5,2],[.5,.75,.9],[1,5,10,20])), dtype=float)
phases = [(0,0),(.5,.5),(0,.5),(.25,.75)]
graph_dir = root / f'GRAPHS_{Path(__file__).stem}'
graph_dir.mkdir(exist_ok=True)

def locate(name):
    for p in (root.parent.parent/'controllers'/'turning_diagnostic'/name, root/name):
        if p.is_file(): return p
    raise FileNotFoundError(name)

def load():
    groups = {}
    path = locate('turning_samples.csv')
    print('Loading:',path)
    with path.open(newline='') as f:
        for r in csv.DictReader(f): groups.setdefault(int(r['trial_id']),[]).append(r)
    assert len(groups)==36
    for rows in groups.values():
        rows.sort(key=lambda r:int(r['sample_index']))
        assert np.allclose(np.diff([float(r['time']) for r in rows]),dt)
    return groups

def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def replay(raw,turn,phase):
    #parallel independent lif neurons for the parameter sweep
    n=len(configs)
    side,diag,gate,epsilon=configs.T
    acc=np.tile(phase,(n,1)).astype(float)
    enc=np.zeros((n,2));v=np.zeros(n);control=np.zeros(n)
    spikes=np.zeros((len(raw),n),dtype=bool);inactive=spikes.copy()
    currents=np.zeros((len(raw),n));potentials=currents.copy()
    for t,sensors in enumerate(raw):
        sensory=side*enc[:,0]-diag*enc[:,1]
        current=sensory+gate*(turn[t-1] if t else 0)
        currents[t]=current
        v=v+.32*(-v+current);potentials[t]=v
        spikes[t]=v>=1;v=np.where(spikes[t],0,v)
        control=control+.32*(-control+sensory)
        inactive[t]=control>=1;control=np.where(inactive[t],0,control)
        signal=np.maximum(0,sensors-67.19)
        acc+=.8*signal[None,:]/(signal.sum()+epsilon[:,None])
        enc=(acc>=1-1e-12).astype(float);acc=np.maximum(0,acc-enc)
    return spikes,inactive,currents,potentials

def main():
    groups=load();rows=[];checks=[]
    print('Configurations:',len(configs),'Recordings:',len(groups),'Phases:',len(phases),flush=True)
    for trial,records in sorted(groups.items()):
        r=records[0];left=r['direction']=='left';side,diag=(2,1) if left else (5,6)
        raw=np.array([[float(a[f'ps{side}_raw']),float(a[f'ps{diag}_raw'])] for a in records])
        turn=np.array([int(a['TURN_L_spike' if left else 'TURN_R_spike']) for a in records])
        angles=np.array([float(a['directed_angle_deg']) for a in records])
        active=np.flatnonzero(turn);lo,hi=int(active[0]),int(active[-1])
        reset_idx=next(i for i,a in enumerate(records) if int(a['reset_spike']))
        residual=angles[-1]-angles[reset_idx]
        for phase_id,phase in enumerate(phases):
            s,c,cur,pot=replay(raw,turn,phase)
            for k,(we,wi,wg,mx) in enumerate(configs):
                pre=int(s[:lo+1,k].sum());hits=np.flatnonzero(s[lo+1:hi,k])+lo+1
                first=int(hits[0]) if len(hits) else -1
                arrival=first+1 if first>=0 else -1
                angle=float(angles[arrival]) if arrival>=0 else float('nan')
                predicted=angle+residual
                rows.append(dict(config=k,side_weight=we,diagonal_inhibition=wi,turn_gate=wg,epsilon=mx,trial=trial,phase=phase_id,direction=r['direction'],start_z=float(r['start_z']),offset=float(r['lateral_offset']),repetition=int(r['repetition']),premature_spikes=pre,inactive_control_spikes=int(c[:,k].sum()),detected=int(first>=0),reset_spike_angle=float(angles[first]) if first>=0 else float('nan'),reset_arrival_angle=angle,predicted_final_angle=predicted,predicted_error=predicted-90,within_10_deg=int(first>=0 and pre==0 and abs(predicted-90)<=10),within_5_deg=int(first>=0 and pre==0 and abs(predicted-90)<=5)))
            #validate the vectorized lif update against the existing class
            for k in (0,len(configs)//2,len(configs)-1):
                neuron=LIFNeuron(tau=.1,resistance=1.,threshold=1.,reset_potential=0.)
                for t,current in enumerate(cur[:,k]):
                    spike,v=neuron.step(float(current),dt)
                    checks.append((abs(v-pot[t,k]),int(spike!=s[t,k])))
    save('relative_turn_termination_trials.csv',rows)
    by_config={k:[] for k in range(len(configs))}
    for r in rows: by_config[r['config']].append(r)
    perf=[]
    for k,(we,wi,wg,mx) in enumerate(configs):
        a=by_config[k];d=[r for r in a if r['detected']]
        per_z=[100*np.mean([r['within_10_deg'] for r in a if r['start_z']==z]) for z in sorted({r['start_z'] for r in a})]
        perf.append(dict(config=k,side_weight=we,diagonal_inhibition=wi,turn_gate=wg,epsilon=mx,trials=len(a),detection_pct=100*len(d)/len(a),within_10_pct=100*np.mean([r['within_10_deg'] for r in a]),within_5_pct=100*np.mean([r['within_5_deg'] for r in a]),worst_position_pct=min(per_z),inactive_control_trials=sum(r['inactive_control_spikes']>0 for r in a),premature_spikes=sum(r['premature_spikes'] for r in a),inactive_control_spikes=sum(r['inactive_control_spikes'] for r in a),mean_absolute_predicted_error=float(np.mean([abs(r['predicted_error']) for r in d])) if d else float('inf')))
    perf.sort(key=lambda r:(-r['worst_position_pct'],-r['within_10_pct'],r['premature_spikes'],r['inactive_control_spikes'],-r['within_5_pct'],r['mean_absolute_predicted_error']))
    save('relative_turn_termination_performance.csv',perf)
    print('Completed trials:',len(rows),'Performance rows:',len(perf))
    print('LIF reference checks:',len(checks),'Maximum potential error:',max(v for v,s in checks),'Spike mismatches:',sum(s for v,s in checks))
    print('Top 10 configurations:')
    for r in perf[:10]: print(r)
    fig,ax=plt.subplots();a=perf[:10];ax.bar([str(r['config']) for r in a],[r['within_10_pct'] for r in a]);ax.set(xlabel='Configuration',ylabel='Predicted alignment within 10 degrees (%)',ylim=(0,105));fig.savefig(graph_dir/'01_top_configurations.png',dpi=300,bbox_inches='tight')
    fig,ax=plt.subplots();best=perf[0]['config'];a=[r for r in rows if r['config']==best and r['detected']];ax.scatter([r['start_z'] for r in a],[r['predicted_final_angle'] for r in a],alpha=.4);ax.axhline(90,ls='--');ax.set(xlabel='Starting Z (m)',ylabel='Predicted final angle (degrees)');fig.savefig(graph_dir/'02_predicted_alignment.png',dpi=300,bbox_inches='tight');plt.show()

if __name__=='__main__': main()
