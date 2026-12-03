import csv
import sys
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np
import matplotlib.pyplot as plt

#paths
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from LIF_neuron import LIFNeuron

graph_dir = root / f'GRAPHS_{Path(__file__).stem}'
graph_dir.mkdir(exist_ok=True)
dt = 0.032
phases = [(0,0,0), (.25,.25,.25), (0,1/3,2/3), (.5,5/6,1/6)]
detectors = [('B',1,2.25),('C',1,3.0),('E',3,.75),('F',3,1.0)]
memories = [('A1',1,3.25,2.5,.25),('D3_low',3,3.25,2.25,3.5),('D3',3,3.25,2.5,3.5),('D3_high',3,3.25,2.75,3.5),('D4',3,3.5,2.5,4),('D5',3,4,2.5,5)]
configs = list(product(detectors, memories, range(len(phases))))

def read_csv(name):
    with (root / name).open(newline='') as f:
        return list(csv.DictReader(f))

def write_csv(name, rows):
    with (root / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def recordings(prefix):
    groups = defaultdict(list)
    for row in read_csv(prefix+'_samples.csv'):
        groups[int(row['trial_id'])].append(row)
    summaries = read_csv(prefix+'_summary.csv')
    assert len(groups)==len(summaries)
    for s in summaries:
        rows = sorted(groups[int(s['trial_id'])], key=lambda r:int(r['sample_index']))
        assert s['status']=='completed'
        assert len(rows)==int(s['total_samples'])
        assert [int(r['sample_index']) for r in rows]==list(range(len(rows)))
        assert np.allclose(np.diff([float(r['time']) for r in rows]),dt,atol=1e-6)
        assert all(int(r['marker_present'])==int(s['marker_present']) for r in rows)
        raw = np.array([[float(r[f'gs{i}_raw']) for i in range(3)] for r in rows])
        assert np.isfinite(raw).all()
        x = np.clip((846-raw)/546,0,1)
        #reference onset is an evaluation label only
        hits = np.flatnonzero(x.mean(axis=1)>=.5)
        onset = int(hits[0]) if len(hits) else -1
        end = int(hits[-1])+1 if len(hits) else -1
        yield dict(name=str(s['trial_id']),expected=int(s['marker_present']),onset=onset,end=end,reset=-1,second=-1,velocity=float(s['wheel_velocity']),offset=float(s['lateral_offset']),angle=float(s['orientation_offset']),noise=0,duration=-1), x

def controlled():
    rng=np.random.default_rng(42)
    profiles={'full':(1,1,1),'two':(1,1,0),'single':(1,0,0),'partial':(.5,.5,.5)}
    for name,profile in profiles.items():
        for duration,noise,rep in product([1,3,5,10,20,40], [0,.05,.15], range(3)):
            if noise==0 and rep: continue
            x=np.zeros((100+duration+160,3)); x[100:100+duration]=profile
            x=np.clip(x+rng.normal(0,noise,x.shape),0,1)
            expected=1 if name=='full' and duration>=20 else -1
            yield dict(name=f'{name}_{duration}_{noise}_{rep}',expected=expected,onset=100,end=100+duration,reset=-1,second=-1,velocity=-1,offset=0,angle=0,noise=noise,duration=duration),x
    for background,noise,rep in product([0,.05,.1],[0,.05,.15],range(3)):
        if noise==0 and rep: continue
        x=np.clip(background+rng.normal(0,noise,(1000,3)),0,1)
        yield dict(name=f'white_{background}_{noise}_{rep}',expected=0,onset=-1,end=-1,reset=-1,second=-1,velocity=-1,offset=0,angle=0,noise=noise,duration=0),x
    for delay in [0,5,20]:
        x=np.zeros((400,3));x[100:140]=1
        reset=220;second=reset+2+delay;x[second:second+40]=1
        yield dict(name=f'reset_{delay}',expected=1,onset=100,end=140,reset=reset,second=second,velocity=-1,offset=0,angle=0,noise=0,duration=40),x

def run(meta,x,det,mem,phase,trace=False):
    d,k,sw=det;m,n,rw,aw,iw=mem
    neurons=[LIFNeuron(tau=.1,resistance=1,threshold=1,reset_potential=0) for _ in range(n+2)]
    #indices are marker, memory population, reset
    W=np.zeros((n+2,n+2));W[1,0]=aw
    W[1:n+1,1:n+1]=rw
    if n>1: np.fill_diagonal(W[1:n+1,1:n+1],0)
    W[1:n+1,-1]=-iw
    acc=np.array(phases[phase][:k], dtype=float)
    enc=np.zeros(k)
    prev=np.zeros(n+2);refv=np.zeros(n+2);refs=prev.copy()
    x=np.vstack((x,np.zeros((120,3))))
    S=np.zeros((len(x),n+2),dtype=np.int8);V=np.zeros_like(S,dtype=float)
    error=0.;mismatch=0
    for t,values in enumerate(x):
        current=W@prev;current[0]+=sw*sum(enc)
        if t==meta['reset']:current[-1]=3.25
        refcurrent=W@refs;refcurrent[0]+=sw*sum(enc)
        if t==meta['reset']:refcurrent[-1]=3.25
        rv=refv+.32*(-refv+refcurrent);rs=(rv>=1).astype(int)
        for i,neuron in enumerate(neurons):
            s,v=neuron.step(float(current[i]),dt);S[t,i]=s;V[t,i]=v
            error=max(error,abs(v-rv[i]));mismatch+=int(s!=rs[i])
        refv=np.where(rs,0,rv);refs=rs;prev=S[t].copy()
        acc+=.8*(np.array([values.mean()]) if k==1 else values)
        enc=(acc>=1-1e-12).astype(int);acc=np.maximum(0,acc-enc)
    activity=S[:,1:n+1].sum(axis=1)>0
    first=np.flatnonzero(activity);onset=meta['onset'];end=meta['end'];reset=meta['reset'];second=meta['second']
    #all shortlisted memories have synchronous steady firing
    persistent=int(np.all(S[-60:,1:n+1]==1))
    pre=int(np.any(activity[:onset])) if onset>=0 else int(np.any(activity))
    reset_ok=-1;reactivated=-1;retained=-1
    if end>=0:
        stop=reset if reset>=0 else len(x)
        retained=int(np.all(S[stop-30:stop,1:n+1]==1))
    if reset>=0:
        reset_ok=int(not np.any(activity[reset+1:second+1]))
        reactivated=int(reset_ok and persistent)
    result={**meta,'detector':d,'memory':m,'phase':phase,'activated':int(len(first)>0),'persistent':persistent,'premature_activation':pre,'retained':retained,'reset_success':reset_ok,'reactivation_success':reactivated,'first_memory_latency':(int(first[0])-onset)*dt if len(first) and onset>=0 else float('nan'),'marker_spikes':int(S[:,0].sum()),'marker_spikes_before_activation':int(S[:first[0],0].sum()) if len(first) else int(S[:,0].sum()),'final_network_rate':float(S[-60:,1:n+1].sum(axis=1).mean()/dt),'potential_error':error,'spike_mismatches':mismatch}
    return result,(x,S,V) if trace else None

if __name__=='__main__':
    rows=[];traces={}
    datasets=[('controlled',list(controlled())),('full',list(recordings('marker_crossing'))),('pilot',list(recordings('marker_crossing_pilot')))]
    for dataset,scenarios in datasets:
        print(dataset,'scenarios:',len(scenarios),'trials:',len(scenarios)*len(configs),flush=True)
        for j,(meta,x) in enumerate(scenarios):
            for det,mem,phase in configs:
                save=dataset=='controlled' and det[0]=='B' and mem[0]=='D3' and phase==0 and meta['name'] in ['full_40_0_0','white_0_0_0','reset_5','single_3_0_0']
                row,trace=run(meta,x,det,mem,phase,save)
                rows.append({'dataset':dataset,**row})
                if trace is not None:traces[meta['name']]=trace
            if (j+1)%20==0:print(dataset,j+1,'/',len(scenarios),flush=True)
    write_csv('marker_memory_trials.csv',rows)
    assert max(r['potential_error'] for r in rows)<1e-9
    assert sum(r['spike_mismatches'] for r in rows)==0
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['detector'],r['memory']].append(r)
    summary=[]
    def pct(rs,key):return 100*np.mean([r[key] for r in rs]) if rs else float('nan')
    for (dataset,d,m),rs in groups.items():
        pos=[r for r in rs if r['expected']==1];neg=[r for r in rs if r['expected']==0];reset=[r for r in rs if r['reset']>=0];lat=[r['first_memory_latency'] for r in pos if r['activated']]
        summary.append(dict(dataset=dataset,detector=d,memory=m,trials=len(rs),positive_trials=len(pos),negative_trials=len(neg),persistent_positive_pct=pct(pos,'persistent'),false_activation_pct=pct(neg,'activated'),false_persistence_pct=pct(neg,'persistent'),premature_positive_pct=pct(pos,'premature_activation'),retention_pct=pct(pos,'retained'),reset_pct=pct(reset,'reset_success'),reactivation_pct=pct(reset,'reactivation_success'),mean_latency=np.mean(lat) if lat else float('nan'),max_latency=max(lat,default=float('nan'))))
    write_csv('marker_memory_summary.csv',summary)
    print('VALIDATION: trials',len(rows),'summary',len(summary),'max potential error',max(r['potential_error'] for r in rows),'spike mismatches',sum(r['spike_mismatches'] for r in rows))
    for r in summary:print(r)
    for metric in ['persistent_positive_pct','false_persistence_pct','mean_latency']:
        fig,ax=plt.subplots(figsize=(12,5));labels=[d[0]+'_'+m[0] for d,m in product(detectors,memories)]
        vals=[r[metric] for r in summary if r['dataset']=='full'];ax.bar(labels,vals);ax.tick_params(axis='x',rotation=65);ax.set_ylabel(metric);fig.tight_layout();fig.savefig(graph_dir/f'{metric}.png',dpi=300,bbox_inches='tight')
    for name,(x,S,V) in traces.items():
        fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True);t=np.arange(len(x))*dt
        axes[0].plot(t,x);axes[0].set_ylabel('Ground intensity')
        axes[1].eventplot([t[S[:,i]>0] for i in range(S.shape[1])]);axes[1].set_ylabel('Neuron index')
        axes[2].plot(t,V);axes[2].set_ylabel('Potential');axes[2].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(graph_dir/f'trace_{name}.png',dpi=300,bbox_inches='tight')
    print('CSV files:',root,'Graphs:',graph_dir)
    plt.show()
