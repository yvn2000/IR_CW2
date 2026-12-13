
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ExperimentRunner import atomic_json


def read(path):
    """loads a json file while supporting files containing a byte order mark"""

    return json.loads(
        path.read_text(encoding='utf-8-sig')
    )


def stop(proc):
    """terminates a running webots process and waits for it to exit"""

    #avoid attempting to terminate a process that has already exited
    if proc.poll() is not None:
        return

    #terminate the entire process tree on windows, including child controllers
    if os.name == 'nt':
        subprocess.run(
            [
                'taskkill',
                '/PID',
                str(proc.pid),
                '/T',
                '/F'
            ],
            capture_output=True,
            timeout=30
        )

    #force termination if the process is still running
    if proc.poll() is None:
        proc.kill()

    proc.wait(timeout=30)


def main():
    """executes and monitors the experiments defined in a campaign manifest"""

    p = argparse.ArgumentParser()

    #require the paths needed to locate webots, the world and campaign configuration
    for name in ('webots', 'world', 'campaign', 'output'):
        p.add_argument('--' + name, required=True)

    p.add_argument('--no-rendering', action='store_true')
    p.add_argument('--extra-retries', type=int, default=0)

    args = p.parse_args()

    if args.extra_retries < 0:
        p.error('extra retries must be nonnegative')

    #resolve paths so they remain valid regardless of the controller working directory
    manifest = Path(args.campaign).resolve()
    plan = read(manifest)

    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)

    webots = Path(args.webots).resolve()
    world = Path(args.world).resolve()

    if not webots.is_file() or not world.is_file():
        raise FileNotFoundError('webots executable or world missing')

    names = [
        i['name'] for i in plan['experiments']
    ]

    #reject duplicate experiment names and names containing invalid directory references
    if (
        len(set(names)) != len(names)
        or any(
            not n
            or Path(n).name != n
            or n in ('.', '..')
            for n in names
        )
    ):
        raise ValueError('invalid or duplicate names')

    #prevent multiple launchers from modifying the same campaign directory
    lock = root / 'launcher.lock'

    fd = os.open(
        lock,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY
    )

    os.write(fd, str(os.getpid()).encode())
    os.close(fd)

    summary = []

    try:
        saved = root / 'campaign.json'

        #prevent an existing campaign from being resumed with a modified manifest
        if saved.exists() and read(saved) != plan:
            raise ValueError('campaign changed')

        atomic_json(saved, plan)

        queue = list(plan['experiments'])

        #execute experiments sequentially in the order defined by the manifest
        for item in queue:
            name = item['name']

            run = root / name
            run.mkdir(exist_ok=True)

            if 'validation_of' in item:
                from ValidateGenome import select

                source = root / item['validation_of']

                #validation requires a successfully completed source experiment
                if not (source / 'completed.json').exists():
                    summary.append(dict(
                        name=name,
                        status='skipped_source_failed',
                        graphs='not_run'
                    ))

                    atomic_json(root / 'summary.json', summary)

                    continue

                config = run / 'validation_input.json'

                #select candidate genomes from the completed training experiment
                cfg = select(
                    source,
                    item.get('count', 3)
                )

                cfg['repetitions'] = item.get('repetitions', 3)

                #ensure resumed validation uses the same candidate genomes and settings
                if config.exists() and read(config) != cfg:
                    raise ValueError('validation input changed')

                atomic_json(config, cfg)

            else:
                #load the configuration of a regular training experiment
                config = (manifest.parent / item['config']).resolve()
                cfg = read(config)

            #prevent changes to the configuration of an existing experiment
            if (
                (run / 'config.json').exists()
                and read(run / 'config.json') != cfg
            ):
                raise ValueError('run configuration changed')

            attempts = run / 'attempts.json'

            #restore the number of previous execution attempts when resuming
            count = (
                read(attempts)['count']
                if attempts.exists()
                else 0
            )

            #restart incomplete experiments until completion or exhaustion of the retry budget
            while (
                not (run / 'completed.json').exists()
                and count < 1 + plan.get('max_restarts', 2) + args.extra_retries
            ):
                count += 1

                atomic_json(
                    attempts,
                    dict(count=count)
                )

                #record modification timestamps of committed trials before restarting
                before = {
                    p.name: p.stat().st_mtime_ns
                    for p in (
                        list(run.glob('generation_*/g*_i*_r*.json'))
                        + list(run.glob('candidate_*_r*.json'))
                    )
                }

                #provide the controller with the configuration and output directory
                env = dict(
                    os.environ,
                    ER_MANAGED='1',
                    ER_CONFIG=str(config),
                    ER_RUN_DIR=str(run)
                )

                #prevent interruption testing settings from leaking between experiments
                env.pop('ER_TEST_INTERRUPT_AFTER', None)

                if item.get('test_interrupt_after'):
                    env['ER_TEST_INTERRUPT_AFTER'] = str(
                        item['test_interrupt_after']
                    )

                #construct the webots command using fast simulation mode
                cmd = (
                    [str(webots), '--batch', '--mode=fast']
                    + (['--no-rendering'] if args.no_rendering else [])
                    + [str(world)]
                )

                print(
                    f'{name}: attempt {count}, existing trials {len(before)}',
                    flush=True
                )

                timed_out = False

                #capture webots and controller output in a separate log for each attempt
                with (run / f'attempt_{count}.log').open('w') as log:
                    proc = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT
                    )

                    started = time.time()

                    try:
                        #monitor the running process for signs of stalled execution
                        while proc.poll() is None:
                            hb = run / 'heartbeat.json'

                            #ignore heartbeat timestamps older than the current attempt
                            last = max(
                                started,
                                hb.stat().st_mtime if hb.exists() else started
                            )

                            if time.time() - last > plan.get('watchdog_seconds', 180):
                                timed_out = True

                                stop(proc)

                                break

                            #avoid continuously polling the process and filesystem
                            time.sleep(.25)

                    finally:
                        stop(proc)

                #inspect committed trial files again after the process has exited
                after = {
                    p.name: p.stat().st_mtime_ns
                    for p in (
                        list(run.glob('generation_*/g*_i*_r*.json'))
                        + list(run.glob('candidate_*_r*.json'))
                    )
                }

                #verify that previously committed trials retain their original timestamps
                preserved = all(
                    after.get(k) == v
                    for k, v in before.items()
                )

                #save an audit record containing recovery and process information
                atomic_json(
                    run / f'attempt_{count}_audit.json',
                    dict(
                        before=len(before),
                        after=len(after),
                        preserved=preserved,
                        returncode=proc.returncode,
                        watchdog=timed_out
                    )
                )

                if not preserved:
                    raise RuntimeError('committed trial changed')

                print(
                    f'{name}: exit {proc.returncode}, committed trials {len(after)}, preserved {preserved}',
                    flush=True
                )

            #determine whether the experiment completed within its execution budget
            complete = (run / 'completed.json').exists()

            graphs = 'not_run'

            #generate evolutionary graphs only for completed nonvalidation experiments
            if (
                complete
                and cfg.get('mode') != 'validation'
                and plan.get('graphs', True)
            ):
                previous = (
                    read(run / 'status.json')
                    if (run / 'status.json').exists()
                    else {}
                )

                #avoid regenerating graphs that were already produced successfully
                if previous.get('graphs') == 'complete':
                    status = dict(
                        name=name,
                        status='complete',
                        attempts=count,
                        graphs='complete'
                    )

                    summary.append(status)

                    atomic_json(root / 'summary.json', summary)

                    continue

                script = (
                    Path(__file__).parent
                    / 'TESTS_EXPERIMENTS/TEST_plot_evolution.py'
                )

                #execute the plotting script using the current python interpreter
                with (run / 'graphs.log').open('w') as log:
                    rc = subprocess.run(
                        [
                            sys.executable,
                            str(script),
                            str(run)
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT
                    ).returncode

                graphs = 'complete' if rc == 0 else 'failed'

            #record the final execution and graph generation status
            status = dict(
                name=name,
                status='complete' if complete else 'failed',
                attempts=count,
                graphs=graphs
            )

            atomic_json(run / 'status.json', status)

            summary.append(status)

            atomic_json(root / 'summary.json', summary)

            print(json.dumps(status), flush=True)

        #generate comparative graphs after all scheduled experiments have been processed
        if plan.get('compare', False):
            script = (
                Path(__file__).parent
                / 'TESTS_EXPERIMENTS/TEST_compare_campaign.py'
            )

            with (root / 'comparison.log').open('w') as log:
                rc = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        str(root)
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT
                ).returncode

            summary.append(dict(
                name='comparison',
                status='complete' if rc == 0 else 'failed',
                graphs='complete' if rc == 0 else 'failed'
            ))

            atomic_json(root / 'summary.json', summary)

    finally:
        #release the campaign lock even if execution raises an exception
        lock.unlink(missing_ok=True)

    #return a nonzero exit code if any experiment or graph generation failed
    return int(any(
        s['status'] != 'complete'
        or s['graphs'] == 'failed'
        for s in summary
    ))


if __name__ == '__main__':
    sys.exit(main())
