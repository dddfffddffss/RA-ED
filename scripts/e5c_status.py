#!/usr/bin/env python3
"""One screen: is the E5c NLL campaign progressing, and is anything blowing up?

Blow-up is the thing to watch, so it is judged three ways and each is reported
separately rather than rolled into one verdict:

  swing   the last-half spread of the eval curve relative to its final value.
          A run still oscillating has not converged and its final number is
          just wherever the oscillation happened to land.
  excess  final val NLL minus the mixture's exact entropy.  The generating
          GMM is reproducible in closed form (modules/dimladder_truth.py), so
          this is a real gap, not a gap against another fit.
  shape   Var(f - log p*), which needs no partition function at all and so is
          the one number the SMC/IS evaluator cannot corrupt.  A large excess
          with a small shape means the estimator broke, not the model.
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRUE_NLL = {'gmm2d': 2.4212, 'gmm6d': 4.5238, 'gmm21d': 7.8609,
            'gmm43d': 12.7169}
DIMS = {'gmm2d': 2, 'gmm6d': 6, 'gmm21d': 21, 'gmm43d': 43}
SWING_OK = 0.2


def swing(curve: list[float]) -> float:
    tail = curve[len(curve) // 2:]
    return (max(tail) - min(tail)) / max(abs(curve[-1]), 1e-12)


def main() -> int:
    runs = sorted(glob.glob(str(ROOT / 'results/synthetic_ladder/*E5c*')))
    if not runs:
        print('no E5c run directories yet')
        return 0

    grand_ok = grand_total = 0
    cells = defaultdict(list)
    for run in runs:
        name = Path(run).name
        try:
            protocol = json.loads((Path(run) / 'protocol.json').read_text())
            expected = protocol['n_jobs']
        except Exception:
            expected = 60
        records = []
        path = Path(run) / 'final_runs.jsonl'
        if path.exists():
            records = [json.loads(l) for l in path.read_text().splitlines()
                       if l.strip()]
        ok = [r for r in records if r.get('status') == 'success']
        bad = len(records) - len(ok)
        grand_ok += len(ok)
        grand_total += expected
        filled = int(24 * len(ok) / max(expected, 1))
        print(f'{name:38s} [{"#" * filled}{"." * (24 - filled)}] '
              f'{len(ok):3d}/{expected}' + (f'  FAILED={bad}' if bad else ''))
        for record in ok:
            params = record['candidate']['params']
            cells[(record['dataset'], float(params.get('energy_scale', 1.0)),
                   float(params.get('rra_alpha', 0.0)))].append(record)

    print(f'\nTOTAL {grand_ok}/{grand_total} '
          f'({100 * grand_ok / max(grand_total, 1):.1f}%)\n')
    if not cells:
        print('no finished jobs yet — nothing to judge')
        return 0

    print(f'{"data":8s}{"es":>5}{"a":>6}{"n":>3}{"NLL":>10}{"sd":>8}'
          f'{"excess":>9}{"shape":>8}{"estim":>9}  flag')
    print('-' * 78)
    for key in sorted(cells, key=lambda k: (DIMS[k[0]], k[1], k[2])):
        dataset, es, alpha = key
        group = cells[key]
        finals = [r['result']['nll_val'][-1] for r in group]
        worst = max(swing(r['result']['nll_val']) for r in group)
        truths = [r['truth'] for r in group if r.get('truth')]
        shape = (statistics.fmean(t['shape_mse'] for t in truths)
                 if truths else None)
        estim = (statistics.fmean(t['estimator_error'] for t in truths)
                 if truths and 'estimator_error' in truths[0] else None)
        mean = statistics.fmean(finals)
        flags = []
        if worst > SWING_OK:
            flags.append(f'UNCONVERGED(swing {worst:.1f})')
        if len(finals) > 1 and statistics.pstdev(finals) > 0.1 * abs(mean):
            flags.append('SEED-SPREAD')
        print(f'{dataset:8s}{es:5g}{alpha:6}{len(finals):3d}{mean:10.2f}'
              f'{(statistics.pstdev(finals) if len(finals) > 1 else 0):8.2f}'
              f'{mean - TRUE_NLL[dataset]:9.2f}'
              f'{(f"{shape:8.2f}" if shape is not None else f"{chr(45):>8}")}'
              f'{(f"{estim:9.2f}" if estim is not None else f"{chr(45):>9}")}'
              f'  {" ".join(flags)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
