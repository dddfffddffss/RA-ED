#!/usr/bin/env python3
"""Run an auditable JSON sweep over free GPUs without editing config files."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest')
    parser.add_argument('--gpus', default='2,3,4,5')
    parser.add_argument('--max-parallel', type=int, default=4)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    spec = json.loads(manifest_path.read_text())
    root = Path(__file__).resolve().parents[1]
    state_dir = root / 'tuning' / 'sweep_logs' / spec['name']
    state_dir.mkdir(parents=True, exist_ok=True)
    gpus = [x.strip() for x in args.gpus.split(',') if x.strip()]
    if not gpus:
        parser.error('at least one GPU is required')

    if 'trials' in spec:
        pending = list(spec['trials'])
    else:
        pending = []
        common_attrs = dict(spec.get('attrs', {}))
        for method, candidates in spec['candidates'].items():
            for index, changes in enumerate(candidates, 1):
                pending.append({
                    'id': f'{method}_{index:02d}', 'method': method,
                    'override': {'attrs': common_attrs, 'methods': {method: changes}},
                })
    running = []
    completed = []
    while pending or running:
        while pending and len(running) < min(args.max_parallel, len(gpus)):
            trial = pending.pop(0)
            gpu = next(g for g in gpus if g not in {r['gpu'] for r in running})
            tag = f"{spec['name']}_{trial['id']}"
            override_path = state_dir / f"{trial['id']}.json"
            override_path.write_text(json.dumps(trial['override'], indent=2) + '\n')
            log_path = state_dir / f"{trial['id']}.launcher.log"
            log_file = log_path.open('w')
            cmd = [
                'python3', '-u', 'main.py', '--exp', spec['exp'],
                '--method', trial['method'], '--gpu', gpu,
                '--override', str(override_path), '--run-tag', tag,
            ]
            proc = subprocess.Popen(cmd, cwd=root, stdout=log_file,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            running.append({'trial': trial, 'gpu': gpu, 'proc': proc,
                            'log_file': log_file, 'started': time.time(), 'cmd': cmd})
            print(f"START {trial['id']} method={trial['method']} gpu={gpu} pid={proc.pid}", flush=True)

        time.sleep(2)
        still_running = []
        for run in running:
            code = run['proc'].poll()
            if code is None:
                still_running.append(run)
                continue
            run['log_file'].close()
            record = {
                'id': run['trial']['id'], 'method': run['trial']['method'],
                'gpu': run['gpu'], 'returncode': code,
                'elapsed_seconds': time.time() - run['started'], 'cmd': run['cmd'],
            }
            completed.append(record)
            (state_dir / 'status.json').write_text(json.dumps(completed, indent=2) + '\n')
            print(f"DONE  {record['id']} code={code} elapsed={record['elapsed_seconds']:.1f}s", flush=True)
            if code != 0:
                print(f"FAILED; see {state_dir / (record['id'] + '.launcher.log')}", flush=True)
        running = still_running

    failures = [x for x in completed if x['returncode'] != 0]
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
