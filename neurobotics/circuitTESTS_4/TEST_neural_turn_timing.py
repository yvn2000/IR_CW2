from pathlib import Path
import csv
import sys
from itertools import product
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from LIF_neuron import LIFNeuron

dt = .032

def locate(name):
    for p in (root.parent.parent/'controllers'/'turning_diagnostic'/name, root/name):
        if p.is_file():
            return p
    raise FileNotFoundError(name)

def save(name, rows):
    with (root/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def simulate(tau, weight, scenario):
    #synchronous turn timer reset circuit
    neurons = [LIFNeuron(tau=t, resistance=1., threshold=1., reset_potential=0.) for t in (.1,tau,.1)]
    s = np.zeros(3)
    history = []
    for k in range(240):
        select = int(scenario != 'silent' and k == 32) + int(scenario == 'repeat' and k == 160)
        current = np.array([3.25*s[0]+3.25*select-.5*s[2],weight*s[0],3.25*s[1]])
        results = [n.step(float(c),dt) for n,c in zip(neurons,current)]
        s = np.array([r[0] for r in results])
        history.append([*s,results[1][1]])
    return np.array(history)

def main():
    groups = {}
    with locate('turning_samples.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            groups.setdefault(int(r['trial_id']),[]).append(r)
    assert len(groups)==36
    for a in groups.values():
        a.sort(key=lambda r:int(r['sample_index']))
        assert np.allclose(np.diff([float(r['time']) for r in a]),dt)
    rows=[]; perf=[]; traces={}
    for tau,n in product([.3,.5,.8,1.],range(19,24)):
        #target threshold crossing halfway between adjacent discrete steps
        weight=1/(1-(1-dt/tau)**(n-.5))
        h=simulate(tau,weight,'normal'); silent=simulate(tau,weight,'silent'); repeat=simulate(tau,weight,'repeat')
        timer=np.flatnonzero(h[:,1]); reset=np.flatnonzero(h[:,2]); turn=np.flatnonzero(h[:,0])
        arrival=int(reset[0]+1) if len(reset) else -1
        valid=bool(len(timer)==len(reset)==1 and arrival==32+n+2 and np.array_equal(turn,np.arange(32,arrival)))
        repeat_ok=bool(np.array_equal(np.flatnonzero(repeat[:,2]),[arrival-1,arrival-1+128]) and np.array_equal(np.flatnonzero(repeat[:,0]),np.r_[np.arange(32,arrival),np.arange(160,arrival+128)]))
        silent_ok=not silent[:,:3].any()
        arows=[]
        for trial,a in groups.items():
            start=next(i for i,r in enumerate(a) if int(r['select_spike']))
            old=next(i for i,r in enumerate(a) if int(r['reset_spike']))
            idx=start+arrival-32
            assert 0<=idx<old
            angle=float(a[idx]['directed_angle_deg']); residual=float(a[-1]['directed_angle_deg'])-float(a[old]['directed_angle_deg'])
            error=angle+residual-90
            arows.append(dict(tau=tau,weight=weight,integration_steps=n,trial=trial,direction=a[0]['direction'],start_z=float(a[0]['start_z']),reset_arrival_step=idx,reset_angle=angle,predicted_final_angle=angle+residual,predicted_error=error,within_5=int(abs(error)<=5),within_10=int(abs(error)<=10)))
        rows.extend(arows)
        perf.append(dict(tau=tau,weight=weight,integration_steps=n,reset_delay_ms=(arrival-32)*dt*1000,normal_ok=int(valid),silent_ok=int(silent_ok),repeat_ok=int(repeat_ok),within_5_pct=100*np.mean([r['within_5'] for r in arows]),within_10_pct=100*np.mean([r['within_10'] for r in arows]),mean_abs_error=np.mean([abs(r['predicted_error']) for r in arows]),worst_abs_error=max(abs(r['predicted_error']) for r in arows)))
        traces[tau,n]=h
    perf.sort(key=lambda r:(-r['normal_ok'],-r['silent_ok'],-r['repeat_ok'],-r['within_5_pct'],r['worst_abs_error'],r['mean_abs_error']))
    save('neural_turn_timing_trials.csv',rows);save('neural_turn_timing_performance.csv',perf)
    print('Configurations:',len(perf),'Recording predictions:',len(rows))
    print('Normal/silent/repeat passes:',*[sum(r[k] for r in perf) for k in ('normal_ok','silent_ok','repeat_ok')])
    for r in perf: print(r)
    graph_dir=root/f'GRAPHS_{Path(__file__).stem}';graph_dir.mkdir(exist_ok=True)
    best=perf[0];h=traces[best['tau'],best['integration_steps']]
    fig,ax=plt.subplots();ax.plot(np.arange(len(h))*dt,h[:,3]);ax.axhline(1,linestyle='--');ax.set(xlabel='Time (s)',ylabel='Timer membrane potential');fig.savefig(graph_dir/'01_timer_potential.png',dpi=300,bbox_inches='tight')
    fig,ax=plt.subplots();ax.step(np.arange(len(h))*dt,h[:,0],label='TURN');ax.step(np.arange(len(h))*dt,h[:,1]+1.5,label='TIMER');ax.step(np.arange(len(h))*dt,h[:,2]+3,label='RESET');ax.legend();ax.set(xlabel='Time (s)',ylabel='Offset spikes');fig.savefig(graph_dir/'02_spikes.png',dpi=300,bbox_inches='tight');plt.show()

if __name__=='__main__':
    main()
