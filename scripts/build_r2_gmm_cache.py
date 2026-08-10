#!/usr/bin/env python3
"""Build deterministic evaluation-GMM caches used by r2 workers."""
import hashlib
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.data_uci import load_uci
from modules.proposal import GMMProposal


def main():
    root = ROOT
    cache_dir = root / 'tuning' / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_root = os.path.abspath(cfg.UCI_DATA_DIR_R2)
    # Keep this identity exactly aligned with modules.experiments._worker_r2.
    # This helper builds the canonical raw-data cache (no dequantization).
    cache_identity = f'{data_root}|dequant=none|seed=0'
    root_key = hashlib.sha256(cache_identity.encode()).hexdigest()[:12]
    for dataset in cfg.UCI_DATASETS_R2:
        train_np, _, _ = load_uci(dataset, root=cfg.UCI_DATA_DIR_R2)
        d = train_np.shape[1]
        path = cache_dir / f'eval_gmm_{root_key}_{dataset}_d{d}_k{cfg.N_GMM_R2}.pt'
        if path.exists():
            print(f'EXISTS {path}', flush=True)
            continue
        print(f'FIT {dataset}: n={len(train_np)} d={d} K={cfg.N_GMM_R2}', flush=True)
        proposal = GMMProposal(cfg.N_GMM_R2, d)
        proposal.fit(train_np, verbose=True)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save({k: v.detach().cpu() for k, v in proposal.state_dict().items()}, tmp)
        os.replace(tmp, path)
        print(f'SAVED {path}', flush=True)


if __name__ == '__main__':
    main()
