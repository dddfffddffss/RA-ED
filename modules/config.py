import json
import os
import torch

from .config_real import *
from .config_synthetic import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _apply_environment_overrides():
    """Reapply main.py run overrides inside spawn-based worker processes."""
    raw = os.environ.get('RAED_RUN_OVERRIDES')
    if not raw:
        return
    spec = json.loads(raw)
    g = globals()
    for name, value in spec.get('attrs', {}).items():
        if name not in g:
            raise ValueError(f'unknown RAED_RUN_OVERRIDES config attribute: {name}')
        g[name] = value

    for suffix in ('1', '2', '3', 'R1', 'R2'):
        methods = g.get(f'METHODS_{suffix}', [])
        kwargs_map = g.get(f'METHOD_KWARGS_{suffix}', {})
        lr_map = g.get(f'METHOD_LR_{suffix}', {})
        for label, changes_in in spec.get('methods', {}).items():
            if label not in methods:
                continue
            changes = dict(changes_in)
            if 'lr' in changes:
                lr_map[label] = float(changes.pop('lr'))
            kwargs_map[label].update(changes)
    g['RUN_OVERRIDES'] = spec


_apply_environment_overrides()
