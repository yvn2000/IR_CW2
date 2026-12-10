import math
from MazeGeometry import clip

class FitnessFunction:
    def __init__(self,variant='F4',alpha=.5,beta=.5,weights=(100,20,10,10,10,10),rotation_allow=2*math.pi,rotation_cap=8*math.pi,rotation_weight=10,contact_hit_weight=0):
        if variant not in ('F1','F2','F3','F4','F5') or not 0<=alpha<=1 or not 0<=beta<=1 or len(weights)!=6 or any(not math.isfinite(w) or w<0 for w in weights):
            raise ValueError('invalid fitness configuration')
        if not math.isfinite(contact_hit_weight) or contact_hit_weight<0: raise ValueError('invalid contact hit weight')
        self.contact_hit_weight=contact_hit_weight
        self.variant,self.alpha,self.beta,self.weights=variant,alpha,beta,tuple(weights)

        if not all(math.isfinite(v) for v in (rotation_allow,rotation_cap,rotation_weight)) or not 0<=rotation_allow<rotation_cap or rotation_weight<0: raise ValueError('invalid rotation penalty')
        self.rotation_allow,self.rotation_cap,self.rotation_weight=rotation_allow,rotation_cap,rotation_weight

    #reward success and progress while discouraging wrong turns, wall contacts and failure
    def score(self,m):
        if m['reason'] not in ('success','wrong_goal','timeout'):
            raise ValueError('trial not valid or not finished')
        for k in ('elapsed','limit','max_progress','final_progress','contact_seconds','behavior'):
            if not math.isfinite(m[k]): raise ValueError('nonfinite metric')
        if m['limit']<=0 or m['elapsed']<0 or not 0<=m['contact_seconds']<=m['elapsed']+1e-9 or not 0<=m['final_progress']<=m['max_progress']<=1 or not 0<=m['behavior']<=1:
            raise ValueError('invalid metric bounds')
        s=int(m['reason']=='success')
        #combine best and final progress so repeated movement cannot accumulate unlimited reward
        p=1. if s else self.alpha*m['max_progress']+(1-self.alpha)*m['final_progress']
        #only successful trials earn a speed bonus
        e=s*clip(1-m['elapsed']/m['limit'])
        #normalize contact duration by the fixed trial limit to avoid rewarding prolonged trials
        c=clip(m['contact_seconds']/m['limit'])
        #a recoverable wrong branch is less costly than reaching the wrong goal
        w=1. if m['reason']=='wrong_goal' else .25*bool(m['wrong_turn'])
        u=1-s
        shaping=0. if self.variant=='F1' else m['behavior'] if self.variant=='F2' else p
        values=(s,shaping,e if self.variant in ('F4','F5') else 0.,-c,-w,-u)
        terms=[a*b for a,b in zip(self.weights,values)]
        r=0.
        #penalize excessive accumulated rotation to discourage spinning
        if self.variant=='F5':
            if not math.isfinite(m['rotation']) or m['rotation']<0: raise ValueError('invalid rotation')
            r=clip((m['rotation']-self.rotation_allow)/(self.rotation_cap-self.rotation_allow))
            terms.append(-self.rotation_weight*r)
        #the selected run also penalizes any detected wall contact regardless of duration
        if self.contact_hit_weight: terms.append(-self.contact_hit_weight*int(m['contact_seconds']>0))
        return dict(R=r,fitness=sum(terms),S=s,P=p,E=e,C=c,W=w,U=u,B=m['behavior'],terms=terms)

    #give the weaker maze extra weight so evolution cannot easily specialize in just one maze
    def aggregate(self,a,b):
        if not a or not b or not all(math.isfinite(v) for v in (*a,*b)): raise ValueError('invalid maze scores')
        a,b=sum(a)/len(a),sum(b)/len(b)
        return (1-self.beta)*(a+b)/2+self.beta*min(a,b)
