from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan.ppo import LossConfig, TrainConfig, Trainer


def main():
    parser = argparse.ArgumentParser()
    for f in dataclasses.fields(TrainConfig):
        if f.name == "loss":
            continue
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    for f in dataclasses.fields(LossConfig):
        parser.add_argument(f"--loss.{f.name}", dest=f"loss_{f.name}", type=type(f.default), default=f.default)
    args = vars(parser.parse_args())
    loss = LossConfig(**{f.name: args.pop(f"loss_{f.name}") for f in dataclasses.fields(LossConfig)})
    Trainer(TrainConfig(**args, loss=loss)).train()


if __name__ == "__main__":
    main()
