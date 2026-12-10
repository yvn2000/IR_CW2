import argparse, json, hashlib, csv
from pathlib import Path
import numpy as np
from ExperimentRunner import atomic_json, read
from FitnessFunction import FitnessFunction


def select(source, count=3):
    source=Path(source)
    if not (source/'completed.json').exists(): raise ValueError('training not complete')
    config=read(source/'config.json'); entries=[]
    for folder in sorted(source.glob('generation_*')):
        pop=read(folder/'population.json')['population']
        for row in read(folder/'individuals.json'):
            i=row['individual']; genome=pop[i]
            entries.append(dict(generation=int(folder.name.split('_')[-1]),individual=i,fitness=row['fitness'],genome=genome))
    seen=set(); candidates=[]
    for row in sorted(entries,key=lambda r:-r['fitness']):
        key=tuple(row['genome'])
        if key in seen: continue
        seen.add(key); candidates.append(row)
        if len(candidates)==count: break
    return dict(mode='validation',architecture=config.get('architecture','MLP'),network=config.get('network',{}),normalizer=config.get('normalizer',{}),fitness=config.get('fitness',{}),limit=config.get('limit',60),repetitions=3,candidates=candidates,source=str(source.resolve()))


def run_validation(config, directory, evaluate):
    root=Path(directory); root.mkdir(parents=True,exist_ok=True)
    manifest=root/'config.json'
    if manifest.exists() and read(manifest)!=config: raise ValueError('configuration mismatch')
    atomic_json(manifest,config); results=[]; trial=0
    fitness=FitnessFunction(**config['fitness'])
    for i,c in enumerate(config['candidates']):
        rows=[]
        for rep in range(config['repetitions']):
            for maze in ('A','B'):
                key=f'candidate_{i:03d}_{maze}_r{rep:03d}'; path=root/(key+'.json')
                if path.exists(): r=read(path)
                else:
                    trial+=1
                    import time
                    atomic_json(root/'heartbeat.json',dict(key=key,time=time.time()))
                    r=evaluate(trial,maze,config['architecture'],np.asarray(c['genome']),config['limit'],config['network'],config['normalizer'],True,key)
                    atomic_json(path,r)
                rows.append(r)
        a=[r for r in rows if r['maze']=='A']; b=[r for r in rows if r['maze']=='B']
        sa=float(np.mean([r['S'] for r in a])); sb=float(np.mean([r['S'] for r in b]))
        results.append(dict(candidate=i,generation=c['generation'],individual=c['individual'],training_fitness=c['fitness'],success_a=sa,success_b=sb,validation_fitness=fitness.aggregate([r['fitness'] for r in a],[r['fitness'] for r in b]),mean_progress=float(np.mean([r['P'] for r in rows])),min_maze_progress=min(float(np.mean([r['P'] for r in a])),float(np.mean([r['P'] for r in b]))),collision_free_success=float(np.mean([r['S'] and r['contact_seconds']==0 for r in rows])),min_collision_free_success=min(float(np.mean([r['S'] and r['contact_seconds']==0 for r in a])),float(np.mean([r['S'] and r['contact_seconds']==0 for r in b]))),timeout_rate=float(np.mean([r['reason']=='timeout' for r in rows])),mean_contact=float(np.mean([r['contact_seconds'] for r in rows])),wrong_turn_rate=float(np.mean([r['wrong_turn'] for r in rows])),mean_success_time=float(np.mean([r['elapsed'] for r in rows if r['S']])) if any(r['S'] for r in rows) else None))
    if any(r['success_a']+r['success_b']>0 for r in results):
        results.sort(key=lambda r:(-min(r['success_a'],r['success_b']),-(r['success_a']+r['success_b']),-r['min_collision_free_success'],-r['collision_free_success'],r['wrong_turn_rate'],r['mean_contact'],-r['validation_fitness']))
    else:
        results.sort(key=lambda r:(-r['validation_fitness'],r['mean_contact']))
    atomic_json(root/'selection_status.json',dict(status='observed_success_both_mazes' if min(results[0]['success_a'],results[0]['success_b'])>0 else 'best_available_candidate'))
    atomic_json(root/'ranking.json',results)
    winner=results[0]; atomic_json(root/'selected_genome.json',dict(**config['candidates'][winner['candidate']],architecture=config['architecture'],network=config['network'],normalizer=config['normalizer'],validation=winner))
    with (root/'ranking.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(winner)); w.writeheader(); w.writerows(results)
    atomic_json(root/'completed.json',dict(trials=len(config['candidates'])*2*config['repetitions']))
    print(json.dumps(results,indent=2),flush=True)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--count',type=int,default=3); p.add_argument('--output',required=True); a=p.parse_args()
    if a.count<1: p.error('count must be positive')
    atomic_json(a.output,select(a.source,a.count))
