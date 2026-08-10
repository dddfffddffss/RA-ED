#!/usr/bin/env python3
"""One-screen status for the RRA-ED campaigns spread over anode21/22/23.

The three nodes write into separate run dirs on the shared NFS tree, so this
reads them all from anywhere.  Splitting by (method, dataset) is exact: every
selection step in the harness keys on that pair, so nothing crosses a shard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('screen', 'confirm', 'final')


def shards() -> list[Path]:
    return sorted(p for p in (ROOT / 'results/r2').glob('*rra_ed*')
                  if p.is_dir() and 'smoke' not in p.name)


def main() -> None:
    total_done = total_expected = 0
    for run_dir in shards():
        protocol = json.loads((run_dir / 'protocol.json').read_text())
        methods = protocol['methods']
        datasets = protocol['datasets']
        per_method = protocol['candidates_per_method']
        expected = {
            'screen': sum(per_method.values()) * len(datasets),
            'confirm': protocol['top_k'] * len(methods) * len(datasets) * 2,
            'final': len(methods) * len(datasets)
                     * len(protocol['final_seeds']),
        }
        print(f'\n{run_dir.name}')
        print(f'  methods={",".join(methods)}  datasets={",".join(datasets)}')
        for stage in STAGES:
            path = run_dir / f'{stage}_runs.jsonl'
            records = []
            if path.exists():
                records = [json.loads(l) for l in path.read_text().splitlines()
                           if l.strip()]
            ok = sum(r['status'] == 'success' for r in records)
            bad = len(records) - ok
            total_done += ok
            total_expected += expected[stage]
            bar_n = int(20 * ok / max(expected[stage], 1))
            bar = '#' * bar_n + '.' * (20 - bar_n)
            flag = f'  FAILED={bad}' if bad else ''
            print(f'    {stage:8s} [{bar}] {ok:4d}/{expected[stage]:<4d}{flag}')

        best = {}
        for stage in ('screen', 'confirm'):
            path = run_dir / f'{stage}_runs.jsonl'
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r['status'] != 'success':
                    continue
                values = r['result'].get('nll_val') or []
                if not values:
                    continue
                key = (r['dataset'], r['method'])
                cand = (float(values[-1]),
                        r['candidate']['params'].get('rra_alpha'),
                        r['candidate']['lr'])
                if key not in best or cand[0] < best[key][0]:
                    best[key] = cand
        for (ds, m), (v, alpha, lr) in sorted(best.items()):
            print(f'    best {ds}/{m}: val={v:.4f}  alpha={alpha}  lr={lr:.0e}')

    print(f'\nTOTAL {total_done}/{total_expected} jobs '
          f'({100 * total_done / max(total_expected, 1):.1f}%)')


if __name__ == '__main__':
    sys.exit(main())
