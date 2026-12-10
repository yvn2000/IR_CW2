import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(__file__).resolve().parent/('GRAPHS_'+Path(__file__).stem)/root.name; out.mkdir(parents=True,exist_ok=True)
def read(p): return json.loads(p.read_text())
rows=[]
for run in sorted(root.iterdir()):
    if not (run/'ranking.json').exists(): continue
    cfg=read(run/'config.json'); source=Path(cfg['source']); training=root/source.name
    if not (training/'config.json').exists(): continue
    tc=read(training/'config.json'); best=read(run/'ranking.json')[0]
    rows.append(dict(run=training.name,group=training.name.rsplit('_seed',1)[0],seed=tc['ga']['seed'],architecture=tc.get('architecture','MLP'),fitness=tc['fitness']['variant'],**best))
if not rows: raise ValueError('no completed validation runs')
with (out/'validation_comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
for metric in ('success_a','success_b','min_maze_progress','mean_contact','wrong_turn_rate','mean_success_time','collision_free_success','min_collision_free_success','timeout_rate'):
    groups=sorted(set(r['group'] for r in rows)); fig,ax=plt.subplots(figsize=(max(8,len(groups)*.55),5))
    for i,g in enumerate(groups):
        values=[r[metric] for r in rows if r['group']==g and r.get(metric) is not None]
        if values: ax.scatter([i]*len(values),values); ax.plot([i-.2,i+.2],[np.mean(values)]*2,color='black')
    ax.set_xticks(range(len(groups)),groups,rotation=70,ha='right'); ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(out/(metric+'.png'),dpi=150); plt.close(fig)
print('validated runs',len(rows),'output',out)
