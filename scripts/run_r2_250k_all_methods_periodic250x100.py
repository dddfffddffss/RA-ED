#!/usr/bin/env python3
"""Entry point for the fair 250k r2 periodic-reference experiment."""
import multiprocessing as mp

from run_r2_100k_all_methods_linear6 import main


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
