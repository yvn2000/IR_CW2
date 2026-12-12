from pathlib import Path
import sys,json,itertools,random
ROOT=Path(__file__).resolve().parents[1]
for folder in ('ERbotics','BBRbotics','neurobotics'):
    sys.path.insert(0,str(ROOT/folder))
from BBRController import BBRController
from NeuroboticsSNN import NeuroboticsSNN
from MLP import MLP
from SensorNormalizer import SensorNormalizer
import numpy as np

CONDITIONS={'nominal':(0.,0.),'left':(-.01,0.),'right':(.01,0.),'heading_negative':(0.,-5.),'heading_positive':(0.,5.)}

def schedule(mode):
    if mode not in ('pilot','reset','full'): raise ValueError('unknown mode')
    conditions=['nominal'] if mode=='pilot' else ['nominal','left'] if mode=='reset' else list(CONDITIONS)
    reps=5 if mode=='full' else 1
    rows=[dict(approach=a,maze=m,condition=c,repetition=r,x_offset=CONDITIONS[c][0],heading_offset=CONDITIONS[c][1]) for a,m,c,r in itertools.product(('BBR','ER','NR'),('A','B'),conditions,range(reps))]
    if mode=='full':
        for r in range(20):
            yaw=float(np.random.RandomState(1000+r).uniform(-5,5))
            for a,m in itertools.product(('BBR','ER','NR'),('A','B')):
                rows.append(dict(approach=a,maze=m,condition='random_heading',repetition=r,x_offset=0.,heading_offset=yaw))
    #shuffle deterministically to reduce systematic order effects
    random.Random(42).shuffle(rows)
    return rows

class Adapter:
    def __init__(self,approach):
        self.approach=approach
        if approach=='BBR': self.model=BBRController(ground_threshold=.5)
        elif approach=='NR': self.model=NeuroboticsSNN()
        elif approach=='ER':
            config=json.loads((ROOT/'controllers/ER_final/genome.json').read_text())
            self.model=MLP(**config['network']); self.model.set_genome(config['genome'])
            self.normalizer=SensorNormalizer(**config['normalizer'])
        else: raise ValueError('unknown approach')
        self.model.reset()
    def step(self,ps,gs):
        if self.approach=='ER': return np.clip(self.model.step(self.normalizer.normalize(ps,gs)),-1,1)*6.28
        return self.model.step(ps,gs)[:2]
