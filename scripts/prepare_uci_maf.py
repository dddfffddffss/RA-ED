#!/usr/bin/env python3
"""Prepare POWER / HEPMASS / MINIBOONE with the MAF-benchmark preprocessing.

The existing `data/uci` split (from M-CNCE) keeps more features than the
tabular-density literature does: POWER 7-D instead of 6-D and MINIBOONE 50-D
instead of 43-D.  Log-likelihood is extensive in dimension, so those splits
cannot be compared against published numbers at all.  This script reproduces
the preprocessing of Papamakarios et al. (MAF), which Nash & Durkan (2019) and
Olmin et al. (2024) both follow, writing to a separate root so the existing
split stays intact.

Per dataset
-----------
POWER (-> 6-D).  From `household_power_consumption.txt`, in MAF's column
order [global_active_power, global_reactive_power, voltage, global_intensity,
sub_metering_1..3, time_of_day].  MAF then deletes column 3 (global_intensity)
and column 1 (global_reactive_power), leaving
[gap, voltage, sm1, sm2, sm3, time].  Uniform dequantisation noise is added
with MAF's per-feature widths: gap 0.001, voltage 0.01, sub-metering 1.0,
time 0.  Shuffled with seed 42, then a 80/10/10 train/val/test tail split.

HEPMASS (-> 21-D).  Same construction as `scripts/prepare_hepmass.py` (1000 GeV
signal rows, trailing column dropped from both splits, train-statistics
standardisation, five discrete columns removed).  The one addition is
`--hepmass-subsample`, which takes a deterministic 1-in-k slice so the row
count matches the published N=525,123; the UCI file now carries ~10x that.

MINIBOONE (-> 43-D).  Signal rows only, outlier rows `col0 < -100` removed,
then MAF's feature filter: drop any column whose *smallest* distinct value
occurs more than 5 times.  That quirk (the count of the smallest key, not the
modal count) is what takes MiniBooNE from 50 to 43 features, so it is
reproduced literally rather than "fixed".

Usage:
    python scripts/prepare_uci_maf.py --root data/uci_maf
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile
from collections import Counter

import numpy as np

POWER_URL = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
             '00235/household_power_consumption.zip')
MINIBOONE_URL = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
                 '00199/MiniBooNE_PID.txt')
MAF_SPLIT_SEED = 42
# Published sizes, used only to report agreement — never to alter the data.
PAPER_SHAPES = {'power': (6, 2_049_280), 'hepmass': (21, 525_123),
                'miniboone': (43, 36_488)}


def _save_split(data: np.ndarray, out_dir: str, name: str) -> None:
    """MAF's tail split, then MAF's train+val standardisation.

    POWER and MINIBOONE are standardised with statistics computed over
    train+validation (MAF's `load_data_normalised` for those two datasets).
    HEPMASS uses train-only statistics and is handled in its own function --
    MAF is inconsistent between datasets and this reproduces it per dataset
    rather than imposing one convention.

    Without this the raw feature scales survive: MINIBOONE reaches mean 1470
    and std 914, which breaks SIGMA_PRIOR_R2, the flow reference and the eval
    GMM all at once.
    """
    n_test = int(0.1 * len(data))
    test = data[-n_test:]
    rest = data[:-n_test]
    n_val = int(0.1 * len(rest))
    val = rest[-n_val:]
    train = rest[:-n_val]

    stats = np.vstack((train, val))
    mu = stats.mean(axis=0)
    sigma = stats.std(axis=0)
    if (sigma <= 0).any():
        raise ValueError(f'{name}: zero-variance features {np.flatnonzero(sigma <= 0)}')
    train = (train - mu) / sigma
    val = (val - mu) / sigma
    test = (test - mu) / sigma

    os.makedirs(out_dir, exist_ok=True)
    for split_name, array in (('train', train), ('val', val), ('test', test)):
        array = np.ascontiguousarray(array, dtype=np.float32)
        if not np.isfinite(array).all():
            raise FloatingPointError(f'{name}/{split_name} has non-finite values')
        np.save(os.path.join(out_dir, f'{split_name}.npy'), array)
    dim, total = train.shape[1], len(train) + len(val) + len(test)
    paper_dim, paper_n = PAPER_SHAPES[name]
    print(f'  {name}: train{train.shape} val{val.shape} test{test.shape}')
    print(f'    D={dim} (paper {paper_dim}{"  OK" if dim == paper_dim else "  MISMATCH"})'
          f'   N={total:,} (paper {paper_n:,})')


def _fetch(url: str, path: str) -> str:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f'  [cached] {path}', flush=True)
        return path
    import urllib.request
    print(f'  downloading {url}', flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)
    return path


def prepare_power(root: str, raw_dir: str) -> None:
    import pandas as pd
    zip_path = _fetch(POWER_URL, os.path.join(raw_dir, 'household_power_consumption.zip'))
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open('household_power_consumption.txt') as handle:
            frame = pd.read_csv(handle, sep=';', na_values='?', low_memory=False)
    frame = frame.dropna()
    # time-of-day in hours; MAF keeps this as the last feature
    time_of_day = (
        pd.to_timedelta(frame['Time']).dt.total_seconds().to_numpy() / 3600.0
    )
    columns = ['Global_active_power', 'Global_reactive_power', 'Voltage',
               'Global_intensity', 'Sub_metering_1', 'Sub_metering_2',
               'Sub_metering_3']
    data = np.column_stack(
        [frame[c].to_numpy(dtype=np.float64) for c in columns] + [time_of_day])

    rng = np.random.RandomState(MAF_SPLIT_SEED)
    rng.shuffle(data)
    n = len(data)
    data = np.delete(data, 3, axis=1)   # global_intensity
    data = np.delete(data, 1, axis=1)   # global_reactive_power
    # MAF's per-feature uniform dequantisation, in the surviving column order
    noise = np.hstack([
        0.001 * rng.rand(n, 1),    # global_active_power
        0.01 * rng.rand(n, 1),     # voltage
        rng.rand(n, 3),            # sub_metering_1..3
        np.zeros((n, 1)),          # time
    ])
    _save_split(data + noise, os.path.join(root, 'power'), 'power')


def prepare_miniboone(root: str, raw_dir: str) -> None:
    path = _fetch(MINIBOONE_URL, os.path.join(raw_dir, 'MiniBooNE_PID.txt'))
    with open(path) as handle:
        lines = handle.read().strip().split('\n')
    n_signal = int(lines[0].split()[0])
    data = np.array([[float(v) for v in line.split()]
                     for line in lines[1:n_signal + 1]], dtype=np.float64)
    data = data[data[:, 0] >= -100]      # sentinel outliers
    # MAF's filter: the count of the SMALLEST distinct value, not the modal
    # count.  Reproduced as written — this is what yields 43 features.
    keep = []
    for index, column in enumerate(data.T):
        counts = Counter(column)
        smallest_key_count = counts[min(counts)]
        if smallest_key_count <= 5:
            keep.append(index)
    removed = data.shape[1] - len(keep)
    print(f'  miniboone: {data.shape[1]} -> {len(keep)} features '
          f'({removed} removed by the smallest-value-count rule)')
    _save_split(data[:, keep], os.path.join(root, 'miniboone'), 'miniboone')


def prepare_hepmass(root: str, raw_dir: str, subsample: int) -> None:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.prepare_hepmass import (
        _load_signal, _discrete_features, EXPECTED_DIM, TRAIN_URL, TEST_URL,
        VALIDATION_FRACTION)
    train_gz = _fetch(TRAIN_URL, os.path.join(raw_dir, '1000_train.csv.gz'))
    test_gz = _fetch(TEST_URL, os.path.join(raw_dir, '1000_test.csv.gz'))
    train = _load_signal(train_gz)
    test = _load_signal(test_gz)
    if subsample > 1:
        # Deterministic stride, so the reduced set is a fixed subset rather
        # than a seed-dependent draw.
        train = train.iloc[::subsample]
        test = test.iloc[::subsample]
        print(f'  hepmass: 1-in-{subsample} stride -> '
              f'train {len(train):,}  test {len(test):,}')
    mu, sigma = train.mean(), train.std()
    train, test = (train - mu) / sigma, (test - mu) / sigma
    removed = _discrete_features(train)
    train, test = train.drop(columns=removed), test.drop(columns=removed)
    if train.shape[1] != EXPECTED_DIM:
        raise ValueError(f'expected {EXPECTED_DIM} features, got {train.shape[1]}')

    train_np = train.to_numpy(dtype=np.float32)
    test_np = test.to_numpy(dtype=np.float32)
    n_val = int(len(train_np) * VALIDATION_FRACTION)
    out_dir = os.path.join(root, 'hepmass')
    os.makedirs(out_dir, exist_ok=True)
    for name, array in (('train', train_np[:-n_val]), ('val', train_np[-n_val:]),
                        ('test', test_np)):
        np.save(os.path.join(out_dir, f'{name}.npy'), array)
    total = len(train_np) + len(test_np)
    paper_dim, paper_n = PAPER_SHAPES['hepmass']
    print(f'  hepmass: train{train_np[:-n_val].shape} val{train_np[-n_val:].shape} '
          f'test{test_np.shape}')
    print(f'    D={train_np.shape[1]} (paper {paper_dim}  OK)   '
          f'N={total:,} (paper {paper_n:,})')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data/uci_maf')
    parser.add_argument('--raw', default='data/uci/_raw')
    parser.add_argument('--datasets', default='power,hepmass,miniboone')
    parser.add_argument('--hepmass-subsample', type=int, default=10,
                        help='1-in-k stride to match the published N; 1 = keep all')
    args = parser.parse_args()
    wanted = [d.strip() for d in args.datasets.split(',') if d.strip()]
    if 'power' in wanted:
        prepare_power(args.root, args.raw)
    if 'miniboone' in wanted:
        prepare_miniboone(args.root, args.raw)
    if 'hepmass' in wanted:
        prepare_hepmass(args.root, args.raw, args.hepmass_subsample)


if __name__ == '__main__':
    main()
