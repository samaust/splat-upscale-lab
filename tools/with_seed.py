"""Run another project's script with a random seed of your choice.

    python tools/with_seed.py SEED script.py [its options]

Programs made from the original 3DGS code always set their seeds to 0, so running one twice says nothing about chance.
This adds SEED to every seed that the script sets, without changing its files.
"""
import random
import runpy
import sys
from pathlib import Path


def shift(module, name, by):
    original = getattr(module, name)
    setattr(module, name, lambda seed: original(seed + by))


def main(argv):
    seed, script, *_ = argv
    if int(seed):
        import numpy as np
        import torch

        for module, name in ((random, "seed"), (np.random, "seed"), (torch, "manual_seed")):
            shift(module, name, int(seed))
    sys.argv = argv[1:]
    sys.path[0] = str(Path(script).resolve().parent)  # as if the script had been started itself
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
