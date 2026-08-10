"""UCI tabular dataset loader for r2.

Expected directory layout:
    data/uci/{dataset}/train.npy   shape (N_train, D)
    data/uci/{dataset}/val.npy     shape (N_val,   D)
    data/uci/{dataset}/test.npy    shape (N_test,  D)

Run `python prepare_uci.py` to download and preprocess.
"""
from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


DATASET_INFO = {
    'power':     {'dim': 7,  'desc': 'Household Electric Power Consumption'},
    'hepmass':   {'dim': 21, 'desc': 'HEPMASS 1000 GeV signal (MAF split)'},
    'miniboone': {'dim': 43, 'desc': 'MiniBooNE Particle Identification'},
}


# Quantisation-bin widths after the fixed POWER train-standardisation used by
# ``../M-CNCE/codes/prepare_uci.py``.  The raw resolutions are respectively
# 0.001 kW, 0.001 kW, 0.01 V, 0.1 A, and 1 Wh for the three sub-meter channels.
# The values below are those raw bin widths divided by the saved train std.
POWER_STANDARDISED_BIN_WIDTHS = np.asarray(
    [
        0.0018925667,
        0.017721176,
        0.00299263,
        0.045045853,
        0.16340637,
        0.17319822,
        0.11863136,
    ],
    dtype=np.float32,
)


def load_uci(dataset: str, root: str = 'data/uci',
             dequantization: str = 'none', noise_seed: int = 0
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train, val, test) arrays standardized to roughly N(0,1).

    ``power_featurewise_centered_uniform`` adds independent centered uniform
    noise with the feature's actual quantisation-bin width.  This turns the
    POWER measurement lattice into a continuous density-estimation benchmark
    without changing the scale of any feature.
    """
    base = os.path.join(root, dataset)
    missing = [s for s in ('train', 'val', 'test')
               if not os.path.exists(os.path.join(base, f'{s}.npy'))]
    if missing:
        raise FileNotFoundError(
            f"UCI '{dataset}' data not found at {base}/. "
            f"Missing: {missing}. Run `python prepare_uci.py` first."
        )
    train = np.load(os.path.join(base, 'train.npy')).astype(np.float32)
    val   = np.load(os.path.join(base, 'val.npy')).astype(np.float32)
    test  = np.load(os.path.join(base, 'test.npy')).astype(np.float32)
    mode = str(dequantization or 'none').lower()
    if mode in ('none', 'off', 'false'):
        pass
    elif mode == 'power_featurewise_centered_uniform':
        if dataset != 'power':
            raise ValueError(f'{mode} is only defined for POWER, got {dataset}')
        if train.shape[1] != len(POWER_STANDARDISED_BIN_WIDTHS):
            raise ValueError(
                'POWER feature count does not match dequantization widths: '
                f'{train.shape[1]} vs {len(POWER_STANDARDISED_BIN_WIDTHS)}'
            )
        rng = np.random.RandomState(int(noise_seed))
        width = POWER_STANDARDISED_BIN_WIDTHS.reshape(1, -1)
        train += rng.uniform(-0.5, 0.5, train.shape).astype(np.float32) * width
        val += rng.uniform(-0.5, 0.5, val.shape).astype(np.float32) * width
        test += rng.uniform(-0.5, 0.5, test.shape).astype(np.float32) * width
    else:
        raise ValueError(f'unknown dequantization mode: {dequantization!r}')
    return train, val, test


def make_loader(data: np.ndarray, batch_size: int, shuffle: bool = True,
                return_indices: bool = False, generator=None) -> DataLoader:
    t = torch.from_numpy(data)
    if return_indices:
        idx = torch.arange(t.shape[0], dtype=torch.long)
        ds = TensorDataset(t, idx)
    else:
        ds = TensorDataset(t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=True, num_workers=0, generator=generator)
