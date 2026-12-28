"""Fit the released candidate reranker using frozen base models. No test labels are used."""

import os
import argparse
from pathlib import Path

import torch

from ..artifacts import local_checkpoint, select_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["pastis", "mtlcc"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("checkpoints"))
    p.add_argument("--out", type=Path, required=True, help="New directory for the fitted heads")
    p.add_argument(
        "--backend",
        choices=["auto", "cuda", "torch"],
        default="auto",
        help="PASTIS temporal backend",
    )
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Re-fitting requires a CUDA GPU with bfloat16 support")
    if not args.data.exists():
        raise FileNotFoundError(args.data)
    if args.dataset == "mtlcc" and args.backend == "cuda":
        raise ValueError("The fused kernel is only used on PASTIS.")
    for row in select_weights([args.dataset + ":posttrained"]):
        local_checkpoint(row["id"], args.weights)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.dataset == "pastis":
        from .pastis.fit import fit

        fit(args.data, args.weights, args.out, args.backend)
    else:
        from .mtlcc.fit import fit

        fit(args.data, args.weights, args.out)
    print(f"Fitted {args.dataset} heads saved under {args.out}")


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    main()
