#!/usr/bin/env python3
"""Prepare the HEPMASS density-estimation benchmark as train/val/test .npy.

Reproduces the preprocessing used by the MAF/NSF tabular-density line of work
(Papamakarios et al., `datasets/hepmass.py`), so that NLLs are comparable with
published HEPMASS numbers:

  1. Use the 1000 GeV mass split (``1000_train.csv``, ``1000_test.csv``).
  2. Keep only signal rows (label == 1), then drop the label.
  3. Drop the trailing feature column from BOTH splits.  The published train
     header carries one name fewer than its data rows, so the reference
     implementation loses that column to a silent pandas misparse and then
     drops the test file's last column to match ("because the data set is
     messed up").  Doing it explicitly on both splits reproduces the same 26
     features without depending on a parser warning.
  4. Standardise both splits with the TRAIN mean/std.
  5. Drop the discrete columns.  Five features take only 2-10 distinct values
     (modal frequency ~30-60% of rows) while the other 21 are continuous with
     43-94% distinct values — a separation of four orders of magnitude, so it
     is identified by the *fraction* of distinct values rather than by the
     reference implementation's absolute "modal count > 5", which is a
     row-count-dependent threshold calibrated for a 10x smaller file.
     26 - 5 = 21 features, matching the canonical HEPMASS dimensionality.
  6. Hold out the last 10% of train as validation.

Note on N: this uses every signal row of the 1000 GeV split (~3.15M train),
about 10x the row count quoted in the original MAF table.  Absolute NLLs are
therefore not directly comparable with published HEPMASS numbers; the
benchmark is used here for method-to-method comparison.

Usage:
    python scripts/prepare_hepmass.py [--root data/uci] [--raw data/uci/_raw]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

TRAIN_URL = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
             '00347/1000_train.csv.gz')
TEST_URL = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
            '00347/1000_test.csv.gz')
# A feature is treated as discrete if fewer than this fraction of its values
# are distinct.  Measured separation on HEPMASS: discrete 0.00001-0.00005,
# continuous 0.43-0.94.  Any threshold in between gives the same answer.
MAX_DISCRETE_UNIQUE_FRACTION = 0.01
EXPECTED_DIM = 21
VALIDATION_FRACTION = 0.1


def _download(url: str, path: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f'  [cached] {path}', flush=True)
        return
    import urllib.request
    print(f'  downloading {url} -> {path}', flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)


N_DATA_FIELDS = 28   # label + 27 features, in both files


def _load_signal(path: str) -> pd.DataFrame:
    # Explicit names: the train header has 27 entries for 28 data fields, so
    # letting pandas infer silently drops a column and shifts nothing visible.
    names = ['label'] + [f'f{i}' for i in range(N_DATA_FIELDS - 1)]
    frame = pd.read_csv(path, header=0, names=names, index_col=False,
                        compression='infer')
    if frame.shape[1] != N_DATA_FIELDS:
        raise ValueError(
            f'{path}: expected {N_DATA_FIELDS} parsed columns, '
            f'got {frame.shape[1]}')
    frame = frame[frame['label'] == 1].drop(columns=['label'])
    # Trailing column dropped from both splits — see the module docstring.
    return frame.drop(columns=[frame.columns[-1]])


def _discrete_features(train: pd.DataFrame) -> list:
    """Columns taking too few distinct values to admit a continuous density."""
    removed = []
    n_rows = len(train)
    for feature in train.columns:
        n_unique = train[feature].nunique()
        if n_unique / n_rows < MAX_DISCRETE_UNIQUE_FRACTION:
            removed.append(feature)
            print(f'    discrete: {feature}  n_unique={n_unique:,} '
                  f'({n_unique / n_rows:.2e} of rows)', flush=True)
    return removed


def prepare_hepmass(root: str, raw_dir: str) -> None:
    train_gz = os.path.join(raw_dir, '1000_train.csv.gz')
    test_gz = os.path.join(raw_dir, '1000_test.csv.gz')
    _download(TRAIN_URL, train_gz)
    _download(TEST_URL, test_gz)

    print('  reading signal rows ...', flush=True)
    train = _load_signal(train_gz)
    test = _load_signal(test_gz)
    if list(train.columns) != list(test.columns):
        raise ValueError(
            'train/test columns disagree after label removal:\n'
            f'  train={list(train.columns)}\n  test={list(test.columns)}'
        )
    print(f'  signal rows: train={len(train):,}  test={len(test):,}  '
          f'features={train.shape[1]}', flush=True)

    # Standardise with TRAIN statistics only — the test split must never
    # contribute to the normalisation.
    mu = train.mean()
    sigma = train.std()
    if (sigma == 0).any():
        raise ValueError(f'zero-variance features in train: '
                         f'{list(sigma.index[sigma == 0])}')
    train = (train - mu) / sigma
    test = (test - mu) / sigma

    removed = _discrete_features(train)
    print(f'  dropping {len(removed)} discrete feature(s)', flush=True)
    train = train.drop(columns=removed)
    test = test.drop(columns=removed)
    if train.shape[1] != EXPECTED_DIM:
        raise ValueError(
            f'expected {EXPECTED_DIM} continuous features after filtering, '
            f'got {train.shape[1]}: {list(train.columns)}')

    train_np = train.to_numpy(dtype=np.float32)
    test_np = test.to_numpy(dtype=np.float32)

    n_validate = int(len(train_np) * VALIDATION_FRACTION)
    if n_validate <= 0:
        raise ValueError('validation split is empty')
    # Canonical split: the tail of train becomes validation (no reshuffle, so
    # the split is reproducible without a seed).
    val_np = train_np[-n_validate:]
    train_np = train_np[:-n_validate]

    out_dir = os.path.join(root, 'hepmass')
    os.makedirs(out_dir, exist_ok=True)
    for name, array in (('train', train_np), ('val', val_np), ('test', test_np)):
        if not np.isfinite(array).all():
            raise FloatingPointError(f'non-finite values in {name} split')
        np.save(os.path.join(out_dir, f'{name}.npy'), array)

    print(f'\n  HEPMASS ready in {out_dir}')
    print(f'    train {train_np.shape}   val {val_np.shape}   test {test_np.shape}')
    print(f'    dim={train_np.shape[1]} (expected 21 for the canonical split)')
    print(f'    train mean|max|={np.abs(train_np.mean(0)).max():.2e}  '
          f'train std range=[{train_np.std(0).min():.4f}, '
          f'{train_np.std(0).max():.4f}]')
    print(f'    test  mean|max|={np.abs(test_np.mean(0)).max():.2e}  '
          f'test  std range=[{test_np.std(0).min():.4f}, '
          f'{test_np.std(0).max():.4f}]')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data/uci',
                        help='output root; writes <root>/hepmass/{train,val,test}.npy')
    parser.add_argument('--raw', default='data/uci/_raw',
                        help='where to cache the downloaded csv.gz files')
    args = parser.parse_args()
    prepare_hepmass(args.root, args.raw)


if __name__ == '__main__':
    main()
