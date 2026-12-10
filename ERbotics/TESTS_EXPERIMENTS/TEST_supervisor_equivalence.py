import sys,runpy,types,json,tempfile,os,contextlib,io,time
from pathlib import Path
import numpy as np
roots=[Path(x).resolve() for x in sys.argv[1:3]]
logs=[]
class Field:
    def __init__(self,r,n): self.r,self.n=r,n
    def setSFVec3f(self,v): self.r.log.append((self.n,'vec',v))
    def setSFRotation(self,v): self.r.log.append((self.n,'rot',v))
class Node:
    def __init__(self,r,n): self.r,self.n=r,n
    def getField(self,n): return Field(self.r,self.n+n)
    def resetPhysics(self): self.r.log.append(('reset',self.n))
    def getPosition(self): return [.007,0,.35]
    def getContactPoints(self,b): return []
    def getVelocity(self): return [0]*6
class Device:
    def __init__(self,r,n): self.r,self.n=r,n
    def enable(self,t): self.r.log.append(('enable',t))
    def getQueueLength(self): return len(self.r.queue)
    def getString(self): return self.r.queue[0]
    def nextPacket(self): self.r.queue.pop(0)
    def send(self,v):
        self.r.log.append(('packet',v)); p=json.loads(v); self.r.trial=p['trial']; k=p['kind']
        if k=='prepare': self.r.pending=('ready',dict(genome_size=len(p['genome'])))
        elif k=='start': self.r.pending=('started',dict(hidden=[0.]*5,state=None)); self.r.seq=0
        elif k=='stop': self.r.pending=('stopped',{}); self.r.active=False
class Supervisor:
    SIMULATION_MODE_FAST=1; SIMULATION_MODE_PAUSE=2
    def __init__(self): self.i=0; self.log=[]; logs.append(self.log); self.queue=[]; self.pending=None; self.active=False
    def getBasicTimeStep(self): return 32
    def getDevice(self,n): return Device(self,n)
    def getFromDef(self,n): return Node(self,n)
    def getTime(self): return self.i*.032
    def simulationSetMode(self,m): self.log.append(('mode',m))
    def simulationQuit(self,c): self.log.append(('quit',c))
    def step(self,t):
        self.i+=1; self.log.append(('step',t))
        if self.pending:
            k,f=self.pending; self.pending=None
            if k=='started': f['tick']=self.i; self.active=True
            self.queue.append(json.dumps(dict(version=1,kind=k,trial=self.trial,**f)))
        elif self.active:
            self.queue.append(json.dumps(dict(version=1,kind='sample',trial=self.trial,seq=self.seq,tick=self.i,ps=[100.]*8,gs=[846.]*3,wheels=[1.,2.],hidden=[0.]*5,state=None))); self.seq+=1
        return 0
sys.modules['controller']=types.SimpleNamespace(Supervisor=Supervisor)
outputs=[]
for root in roots:
    sys.path.insert(0,str(root/'ERbotics'))
    for name in ('MLP','DeepMLP','RNN','CTRNN','TrainingProtocol','MazeGeometry','TrialEvaluator','FitnessFunction','ExperimentRunner','ValidateGenome','RobustnessEvaluation','GeneticAlgorithm'): sys.modules.pop(name,None)
    import ExperimentRunner
    def run(config,output,evaluate):
        for trial,maze in enumerate(('A','B'),1): evaluate(trial,maze,'MLP',np.zeros(72),.064,record_key=maze)
    ExperimentRunner.run_experiment=run
    with tempfile.TemporaryDirectory() as d:
        p=Path(d); (p/'config.json').write_text('{}'); os.environ.update(ER_CONFIG=str(p/'config.json'),ER_RUN_DIR=str(p/'out'),ER_MANAGED='1')
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream): runpy.run_path(str(root/'controllers/ER_supervisor/ER_supervisor.py'),run_name='__main__')
        rows=[json.loads(l) for l in stream.getvalue().splitlines() if l.startswith('{')]
        assert len(rows)==2
        for row in rows: row.pop('real_seconds')
        outputs.append((rows,{f.name:f.read_bytes() for f in (p/'out'/'traces').glob('*.csv')}))
assert logs[0]==logs[1]; assert outputs[0]==outputs[1]; assert len(outputs[0][1])==2
print('exact supervisor device trace:',len(logs[0]),'events; two trial metrics and CSV files match (excluding wall time)')
