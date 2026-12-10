import csv
import math
import time
import itertools
import numpy as np
from pathlib import Path
from ExperimentRunner import atomic_json, read


def rotated_pose(rotation, degrees):
    #compose a world vertical rotation with the original robot orientation
    if degrees == 0:
        return list(rotation)
    axis = np.asarray(rotation[:3], dtype=float)
    axis /= np.linalg.norm(axis)
    w = math.cos(rotation[3]/2)
    v = axis*math.sin(rotation[3]/2)
    a = math.radians(degrees)/2
    u = np.array([0., math.sin(a), 0.])
    c = math.cos(a)
    q = c*w - np.dot(u,v)
    xyz = c*v + w*u + np.cross(u,v)
    norm = np.linalg.norm(xyz)
    return [*(xyz/norm).tolist(), 2*math.atan2(norm,q)]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(name, rows):
    #count collision free success over all trials including failures
    def rate(rs, clean=False):
        return sum(bool(r['S']) and (not clean or r['contact_seconds']==0) for r in rs)/len(rs)
    a = [r for r in rows if r['maze']=='A']
    b = [r for r in rows if r['maze']=='B']
    times = [r['elapsed'] for r in rows if r['S']]
    return dict(candidate=name,trials=len(rows),success_a=rate(a),success_b=rate(b),success=rate(rows),clean_a=rate(a,True),clean_b=rate(b,True),collision_free_success=rate(rows,True),wrong_turn_rate=float(np.mean([r['wrong_turn'] for r in rows])),timeout_rate=float(np.mean([r['reason']=='timeout' for r in rows])),mean_contact=float(np.mean([r['contact_seconds'] for r in rows])),contact_events=sum(r['contact_events'] for r in rows),mean_success_time=float(np.mean(times)) if times else None,mean_path=float(np.mean([r['path'] for r in rows])),min_clearance=min(r['min_clearance'] for r in rows))


def run_robustness(config, directory, evaluate):
    root=Path(directory); root.mkdir(parents=True,exist_ok=True)
    manifest=root/'config.json'
    if manifest.exists() and read(manifest)!=config:
        raise ValueError('configuration mismatch')
    atomic_json(manifest,config)
    all_rows=[]; ranking=[]; trial=0
    for i,c in enumerate(config['candidates']):
        rows=[]
        for j,(maze,x,h,rep) in enumerate(itertools.product(('A','B'),config['x_offsets'],config['heading_offsets'],range(config['repetitions']))):
            trial+=1
            key=f'robust_{i:02d}_{j:03d}'
            path=root/(key+'.json')
            if path.exists():
                r=read(path)
            else:
                atomic_json(root/'heartbeat.json',dict(key=key,time=time.time()))
                r=evaluate(trial,maze,c['architecture'],np.asarray(c['genome']),config['limit'],c['network'],c['normalizer'],True,key,x_offset=x,heading_offset=h,mask_ground=c.get("mask_ground",False),cue_profile=c.get("cue_profile"),cue_start=c.get("cue_start",0))
                r.update(candidate=c['name'],x_offset=x,heading_offset=h,repetition=rep)
                atomic_json(path,r)
            rows.append(r); all_rows.append(r)
        ranking.append(summarize(c['name'],rows))
    ranking.sort(key=lambda r:(-min(r['success_a'],r['success_b']),-r['success'],-min(r['clean_a'],r['clean_b']),-r['collision_free_success'],r['wrong_turn_rate'],r['mean_contact'],r['mean_success_time'] if r['mean_success_time'] is not None else math.inf))
    atomic_json(root/'ranking.json',ranking)
    write_csv(root/'ranking.csv',ranking)
    write_csv(root/'trials.csv',all_rows)
    winner=next(c for c in config['candidates'] if c['name']==ranking[0]['candidate'])
    atomic_json(root/'selected_genome.json',dict(**winner,robustness=ranking[0]))
    atomic_json(root/'completed.json',dict(trials=len(all_rows)))
    print(ranking,flush=True)
