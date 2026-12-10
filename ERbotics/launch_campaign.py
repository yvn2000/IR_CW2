import argparse, json, os, subprocess, sys, time
from pathlib import Path
from ExperimentRunner import atomic_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def stop(proc):
    if proc.poll() is not None:
        return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=30)
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=30)


def main():
    p=argparse.ArgumentParser()
    for name in ('webots','world','campaign','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--no-rendering',action='store_true')
    p.add_argument('--extra-retries',type=int,default=0)
    args=p.parse_args()
    if args.extra_retries<0: p.error('extra retries must be nonnegative')
    manifest=Path(args.campaign).resolve(); plan=read(manifest)
    root=Path(args.output).resolve(); root.mkdir(parents=True,exist_ok=True)
    webots=Path(args.webots).resolve(); world=Path(args.world).resolve()
    if not webots.is_file() or not world.is_file(): raise FileNotFoundError('webots executable or world missing')
    names=[i['name'] for i in plan['experiments']]
    if len(set(names))!=len(names) or any(not n or Path(n).name!=n or n in ('.','..') for n in names): raise ValueError('invalid or duplicate names')
    lock=root/'launcher.lock'; fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode()); os.close(fd)
    summary=[]
    try:
        saved=root/'campaign.json'
        if saved.exists() and read(saved)!=plan: raise ValueError('campaign changed')
        atomic_json(saved,plan)
        queue=list(plan['experiments'])
        for item in queue:
            name=item['name']; run=root/name; run.mkdir(exist_ok=True)
            if 'validation_of' in item:
                from ValidateGenome import select
                source=root/item['validation_of']
                if not (source/'completed.json').exists():
                    summary.append(dict(name=name,status='skipped_source_failed',graphs='not_run')); atomic_json(root/'summary.json',summary); continue
                config=run/'validation_input.json'
                cfg=select(source,item.get('count',3)); cfg['repetitions']=item.get('repetitions',3)
                if config.exists() and read(config)!=cfg: raise ValueError('validation input changed')
                atomic_json(config,cfg)
            else:
                config=(manifest.parent/item['config']).resolve(); cfg=read(config)
            if (run/'config.json').exists() and read(run/'config.json')!=cfg: raise ValueError('run configuration changed')
            attempts=run/'attempts.json'; count=read(attempts)['count'] if attempts.exists() else 0
            while not (run/'completed.json').exists() and count<1+plan.get('max_restarts',2)+args.extra_retries:
                count+=1; atomic_json(attempts,dict(count=count))
                before={p.name:p.stat().st_mtime_ns for p in list(run.glob('generation_*/g*_i*_r*.json'))+list(run.glob('candidate_*_r*.json'))}
                env=dict(os.environ,ER_MANAGED='1',ER_CONFIG=str(config),ER_RUN_DIR=str(run))
                env.pop('ER_TEST_INTERRUPT_AFTER',None)
                if item.get('test_interrupt_after'): env['ER_TEST_INTERRUPT_AFTER']=str(item['test_interrupt_after'])
                cmd=[str(webots),'--batch','--mode=fast']+(['--no-rendering'] if args.no_rendering else [])+[str(world)]
                print(f'{name}: attempt {count}, existing trials {len(before)}',flush=True)
                timed_out=False
                with (run/f'attempt_{count}.log').open('w') as log:
                    proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                    started=time.time()
                    try:
                        while proc.poll() is None:
                            hb=run/'heartbeat.json'
                            last=max(started,hb.stat().st_mtime if hb.exists() else started)
                            if time.time()-last>plan.get('watchdog_seconds',180):
                                timed_out=True; stop(proc); break
                            time.sleep(.25)
                    finally: stop(proc)
                after={p.name:p.stat().st_mtime_ns for p in list(run.glob('generation_*/g*_i*_r*.json'))+list(run.glob('candidate_*_r*.json'))}
                preserved=all(after.get(k)==v for k,v in before.items())
                atomic_json(run/f'attempt_{count}_audit.json',dict(before=len(before),after=len(after),preserved=preserved,returncode=proc.returncode,watchdog=timed_out))
                if not preserved: raise RuntimeError('committed trial changed')
                print(f'{name}: exit {proc.returncode}, committed trials {len(after)}, preserved {preserved}',flush=True)
            complete=(run/'completed.json').exists(); graphs='not_run'
            if complete and cfg.get('mode')!='validation' and plan.get('graphs',True):
                previous=read(run/'status.json') if (run/'status.json').exists() else {}
                if previous.get('graphs')=='complete':
                    status=dict(name=name,status='complete',attempts=count,graphs='complete')
                    summary.append(status); atomic_json(root/'summary.json',summary); continue
                script=Path(__file__).parent/'TESTS_EXPERIMENTS/TEST_plot_evolution.py'
                with (run/'graphs.log').open('w') as log:
                    rc=subprocess.run([sys.executable,str(script),str(run)],stdout=log,stderr=subprocess.STDOUT).returncode
                graphs='complete' if rc==0 else 'failed'
            status=dict(name=name,status='complete' if complete else 'failed',attempts=count,graphs=graphs)
            atomic_json(run/'status.json',status); summary.append(status); atomic_json(root/'summary.json',summary)
            print(json.dumps(status),flush=True)
        if plan.get('compare',False):
            script=Path(__file__).parent/'TESTS_EXPERIMENTS/TEST_compare_campaign.py'
            with (root/'comparison.log').open('w') as log:
                rc=subprocess.run([sys.executable,str(script),str(root)],stdout=log,stderr=subprocess.STDOUT).returncode
            summary.append(dict(name='comparison',status='complete' if rc==0 else 'failed',graphs='complete' if rc==0 else 'failed')); atomic_json(root/'summary.json',summary)
    finally: lock.unlink(missing_ok=True)
    return int(any(s['status']!='complete' or s['graphs']=='failed' for s in summary))

if __name__=='__main__': sys.exit(main())
