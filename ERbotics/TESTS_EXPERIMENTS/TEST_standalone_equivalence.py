import sys,runpy,types,random
from pathlib import Path
root=Path(sys.argv[1]).resolve(); new=Path(sys.argv[2]).resolve()
# compare full standalone device call traces in deterministic mock
class Device:
 def __init__(self,r,n): self.r=r; self.n=n
 def enable(self,t): self.r.log.append((self.n,'enable',t))
 def setPosition(self,t): self.r.log.append((self.n,'position',t))
 def setVelocity(self,t): self.r.log.append((self.n,'velocity',t))
 def getValue(self): return self.r.values[self.n]
class Robot:
 def __init__(self): self.log=[]; logs.append(self.log); self.i=0; self.rng=random.Random(42); self.values={}
 def getBasicTimeStep(self): return 32
 def getDevice(self,n): self.log.append(('device',n)); return Device(self,n)
 def step(self,t):
  self.i+=1; self.log.append(('step',t)); self.values={**{f'ps{i}':self.rng.uniform(-100,4500) for i in range(8)},**{f'gs{i}':self.rng.uniform(-100,1200) for i in range(3)}}; return -1 if self.i>1032 else 0
logs=[]; sys.modules['controller']=types.SimpleNamespace(Robot=Robot)
for r in [root,new]:
 sys.path.insert(0,str(r/'ERbotics'))
 for m in ['MLP','SensorNormalizer']: sys.modules.pop(m,None)
 runpy.run_path(str(r/'controllers/ER_final/ER_final.py'),run_name='__main__')
assert logs[0]==logs[1]; print('mock standalone: exact device call trace',len(logs[0]),'events; 1000 navigation steps')
