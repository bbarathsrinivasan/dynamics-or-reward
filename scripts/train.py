"""python scripts/train.py --task cartpole-swingup --seed 0 --out_dir runs/dense_s0 [--epochs 100 ...]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dor.config import parse_args
from dor.mbpo import train

if __name__ == "__main__":
    train(parse_args())
