#!/usr/bin/env python
"""Write a step-0 checkpoint so evaluate_ensemble.py can score an untrained model.

The point is to separate what the *base distribution* hands over for free from
what the network actually learned. Smoothed noise is already spatially
correlated along the source structure's k-NN graph, so an untrained model
sampling from it produces correlated displacements -- low in the dense core,
high at termini and surface -- which is the shape of a real RMSF profile. If
`profile r` is already high at step 0, then a trained smoothing arm scoring
+0.83 has inherited it rather than learned it, and the metric says nothing
about the model.

README section 18 records the same trap for `moved` and `spread` with white
noise (0.61 and 0.86 at initialisation, from a network producing bond loss
9.93 -- a destroyed protein). This extends the check to the smoothed base and
to `profile r`.

    python scripts/diagnostics/untrained_checkpoint.py \
        --config checkpoints_ab_scale_free/b_raw8/config.yaml \
        --output checkpoints_ab_scale_free/init_raw8/last.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from protein_flow.config import load_config
from protein_flow.models.dual_graph_flow import DualGraphFlowModel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(args.seed)
    model = DualGraphFlowModel(config)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "step": 0}, output)
    # evaluate_ensemble.py reads the config next to the checkpoint by path, so
    # keep the arm's own config beside it rather than making the caller pass
    # a config that belongs to a different directory.
    shutil.copy(args.config, output.parent / "config.yaml")
    print(f"wrote untrained checkpoint: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
