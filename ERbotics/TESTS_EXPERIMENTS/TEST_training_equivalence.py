import sys, runpy, types, json, random
from pathlib import Path
import numpy as np

#compare complete packet bytes and device operations using scripted trial boundaries
roots=[Path(x).resolve() for x in sys.argv[1:3]]
logs=[]
class Device:
    def __init__(self,r,n): self.r,self.n=r,n
    def enable(self,t): self.r.log.append((self.n,'enable',t))
    def setPosition(self,v): self.r.log.append((self.n,'position',v))
    def setVelocity(self,v): self.r.log.append((self.n,'velocity',v))
    def getValue(self): return self.r.values[self.n]
    def getQueueLength(self): return len(self.r.queue)
    def getString(self): return self.r.queue[0]
    def nextPacket(self): self.r.queue.pop(0)
    def send(self,v): self.r.log.append(('packet',v))
class Robot:
    def __init__(self):
        self.i=0; self.queue=[]; self.log=[]; logs.append(self.log); self.rng=random.Random(42)
        self.schedule={}
        for j,arch in enumerate(('MLP','DeepMLP','RNN','CTRNN','MLP','MLP')):
            model=__import__(arch).__dict__[arch]()
            genome=np.random.default_rng(j).uniform(-1,1,model.genome_size).tolist()
            t=1+j*15; trial=j+1
            self.schedule[t]=dict(kind='prepare',trial=trial,architecture=arch,network={},normalizer={},genome=genome,mask_ground=j==4,cue_profile=[[300]*3]*3 if j==5 else None,cue_start=2)
            self.schedule[t+2]=dict(kind='start',trial=trial)
            self.schedule[t+12]=dict(kind='stop',trial=trial)
        self.schedule[91]=dict(kind='prepare',trial=7,architecture='MLP',network={},normalizer={},genome=[0])
    def getBasicTimeStep(self): return 32
    def getTime(self): return self.i*.032
    def getDevice(self,n): self.log.append(('device',n)); return Device(self,n)
    def step(self,t):
        self.i+=1; self.log.append(('step',t)); self.values={**{f'ps{i}':self.rng.uniform(-100,4500) for i in range(8)},**{f'gs{i}':self.rng.uniform(-100,1200) for i in range(3)}}
        if self.i in self.schedule: self.queue.append(json.dumps(dict(version=1,**self.schedule[self.i])))
        return -1 if self.i>94 else 0
sys.modules['controller']=types.SimpleNamespace(Robot=Robot)
for root in roots:
    sys.path.insert(0,str(root/'ERbotics'))
    for name in ('MLP','DeepMLP','RNN','CTRNN','SensorNormalizer','TrainingProtocol'): sys.modules.pop(name,None)
    runpy.run_path(str(root/'controllers/ER_training/ER_training.py'),run_name='__main__')
assert logs[0]==logs[1]
from collections import Counter
counts=Counter(json.loads(e[1])['kind'] for e in logs[0] if e[0]=='packet')
assert counts==dict(ready=6,started=6,sample=54,stopped=6,error=1),counts
print('exact training device trace:',len(logs[0]),'events; packets:',dict(counts))
