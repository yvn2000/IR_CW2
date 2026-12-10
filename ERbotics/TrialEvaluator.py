import math
from MazeGeometry import MazeGeometry, clip

class TrialEvaluator:
    def __init__(self,target,limit=60.,dt=.032,geometry=None,start=(.007,.35)):
        if target not in ('left','right') or not math.isfinite(limit) or not math.isfinite(dt) or limit<=0 or dt<=0:
            raise ValueError('invalid trial configuration')
        self.target,self.limit,self.dt=target,limit,dt
        self.geometry=geometry or MazeGeometry()
        self.max_steps=math.ceil(limit/dt-1e-10)
        self.steps=self.contact_steps=self.contact_events=self.streak=self.longest=0
        self.wrong_steps=self.wrong_entries=0
        self.touching=self.was_wrong=self.wrong_turn=False
        self.first_branch=self.reason=''
        self.previous=start
        self.path=self.rotation=self.behavior_sum=0.
        self.final_progress=self.max_progress=self.geometry.progress(*start,target)
        self.min_clearance=float('inf')

    def update(self,x,z,contact,left,right,ps,yaw_delta=0.):
        if self.reason: raise RuntimeError('trial already terminated')
        if len(ps)!=8 or not all(math.isfinite(v) for v in (x,z,left,right,yaw_delta,*ps)):
            raise ValueError('invalid sample')
        self.steps+=1
        #measure actual planar travel rather than assuming wheel commands equal displacement
        self.path+=math.dist(self.previous,(x,z)); self.previous=(x,z)
        self.rotation+=abs(yaw_delta)
        self.min_clearance=min(self.min_clearance,min(self.geometry.distances(x,z).values())-.037)
        #count both contact duration and transitions into contact
        self.contact_steps+=int(bool(contact))
        self.contact_events+=int(bool(contact) and not self.touching)
        self.touching=bool(contact)
        self.streak=self.streak+1 if contact else 0
        self.longest=max(self.longest,self.streak)
        b=self.geometry.branch(x,z)
        if b and not self.first_branch: self.first_branch=b
        wrong=bool(b and b!=self.target)
        self.wrong_turn|=wrong
        self.wrong_entries+=int(wrong and not self.was_wrong)
        self.wrong_steps+=int(wrong); self.was_wrong=wrong
        self.final_progress=self.geometry.progress(x,z,self.target)
        self.max_progress=max(self.max_progress,self.final_progress)
        l,r=max(-1,min(1,left/6.28)),max(-1,min(1,right/6.28))
        proximity=max(clip((p-67.19)/(800-67.19)) for p in ps)
        self.behavior_sum+=max(0,(l+r)/2)*(1-math.sqrt(abs(l-r)/2))*(1-proximity)
        #end trials at either goal or the shared time limit
        goal=self.geometry.goal(x,z)
        if goal: self.reason='success' if goal==self.target else 'wrong_goal'
        elif self.steps>=self.max_steps: self.reason='timeout'
        return self.reason

    def metrics(self):
        return dict(reason=self.reason,elapsed=self.steps*self.dt,limit=self.limit,max_progress=self.max_progress,final_progress=self.final_progress,contact_seconds=self.contact_steps*self.dt,contact_events=self.contact_events,longest_contact=self.longest*self.dt,wrong_turn=self.wrong_turn,wrong_entries=self.wrong_entries,wrong_seconds=self.wrong_steps*self.dt,first_branch=self.first_branch,path=self.path,rotation=self.rotation,min_clearance=self.min_clearance,behavior=self.behavior_sum/max(1,self.steps))
