from pathlib import Path
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from NeuroboticsSNN import NeuroboticsSNN
from DeterministicRateEncoder import DeterministicRateEncoder
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


def main():
    out = Path(__file__).resolve().parent / ('GRAPHS_' + Path(__file__).stem)
    out.mkdir(exist_ok=True)
    dt = .032
    levels = [0, .25, .5, .75, 1]
    n = 100
    t = (np.arange(n) + 1) * dt
    #use the final normalization and encoder implementations
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rows = []
    for i, level in enumerate(levels):
        raw = 67.19 + level * (800 - 67.19)
        value = NeuroboticsSNN.normalize([raw]*8, [846]*3)[0]
        enc = DeterministicRateEncoder(max_frequency=25, dt=dt)
        spikes = []
        for time in t:
            spike, target = enc.step(value)
            spikes.append(spike)
            rows.append([time, raw, value, target, spike])
        rate = sum(spikes)/(n*dt)
        assert abs(rate - 25*level) < 1e-9
        ax.eventplot(t[np.array(spikes)==1], lineoffsets=i, linelengths=.65)
        print(f'input={value:.2f} spikes={sum(spikes)} measured={rate:.3f} Hz')
    ax.set(yticks=range(5), yticklabels=[f'{v:.2f} | {25*v:g} Hz' for v in levels], xlabel='Time (s)', ylabel='Normalized input | firing rate', title='Deterministic sensory rate encoding', xlim=(0, n*dt+.03))
    fig.tight_layout(); fig.savefig(out/'01_rate_encoding.png', dpi=220); plt.close(fig)
    with (out/'encoding_trace.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['time_s','raw_proximity','normalized','target_hz','spike']); w.writerows(rows)
    #feed controlled motor spikes into the actual final decoder
    decoder = BidirectionalMotorDecoder(window_steps=6, dt=dt, reference_frequency=31.25, max_velocity=6.28)
    rows=[]
    for k in range(96):
        phase=k//24
        lf=int(phase==1 or (phase==2 and k%2==0))
        lr=int(phase==3)
        rf=int(phase in (1,2))
        rr=0
        left,right,d=decoder.step(lf,lr,rf,rr)
        rows.append([(k+1)*dt,lf,lr,rf,rr,left,right])
    a=np.array(rows)
    for k, expected in [(23,(0,0)),(47,(6.28,6.28)),(71,(3.14,6.28)),(95,(-6.28,0))]:
        assert np.allclose(a[k,5:],expected)
    fig, (ax,bx)=plt.subplots(2,1,figsize=(9,5),sharex=True,gridspec_kw={'height_ratios':[1,1.3]})
    for i,name in enumerate(['LF','LR','RF','RR']):
        ax.eventplot(a[a[:,i+1]==1,0],lineoffsets=i,linelengths=.65)
    ax.set(yticks=range(4),yticklabels=['LF','LR','RF','RR'],ylabel='Motor spikes',title='Bidirectional motor decoding (6-step window)')
    bx.step(a[:,0],a[:,5],where='post',label='Left wheel'); bx.step(a[:,0],a[:,6],where='post',label='Right wheel',linestyle='--')
    bx.set(xlabel='Time (s)',ylabel='Command (rad/s)',yticks=[-6.28,-3.14,0,3.14,6.28]); bx.legend(loc='lower left')
    for axis in (ax,bx):
        for k in (24,48,72): axis.axvline(k*dt,color='gray',linestyle=':',linewidth=.8)
    fig.tight_layout(); fig.savefig(out/'02_motor_decoding.png',dpi=220); plt.close(fig)
    with (out/'decoding_trace.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['time_s','LF','LR','RF','RR','left_rad_s','right_rad_s']); w.writerows(rows)
    print('decoder steady-state checks passed; saved',out)

if __name__=='__main__':
    main()
