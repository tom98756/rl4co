"""Quick comparison: POMO-floor vs Dual-Granularity SAPN.

Usage:
    python run_dual_exp.py [--epochs 15] [--batch_size 512]
"""

import argparse, os, time
import torch
import torch.nn as nn
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar

from rl4co.envs import MFPDPEnv
from rl4co.models.zoo.am import AttentionModelPolicy
from rl4co.models.zoo.pomo import POMO
from rl4co.models.zoo.sapn import SAPNPolicy, SAPN


def make_env(num_pd=20, num_floor=3, num_lift=3):
    return MFPDPEnv(generator_params={
        "num_pd_loc": num_pd, "num_lift_loc": num_lift, "num_floor": num_floor,
    })


def train_one(model, name, max_epochs, log_dir):
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(log_dir, name, "ckpt"),
        filename="best-{epoch}-{val/reward:.4f}",
        monitor="val/reward", mode="max", save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator="gpu", devices=1,
        precision="16-mixed",
        callbacks=[ckpt_cb, RichProgressBar()],
        default_root_dir=os.path.join(log_dir, name),
        gradient_clip_val=1.0,
        logger=pl.loggers.CSVLogger(log_dir, name=name),
        num_sanity_val_steps=0,
    )
    t0 = time.time()
    trainer.fit(model)
    elapsed = time.time() - t0
    score = ckpt_cb.best_model_score
    print(f"\n[{name}] {elapsed/60:.1f} min | best val reward: {score:.4f}")
    return float(score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--floors", type=int, default=3)
    parser.add_argument("--lifts", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    env = make_env(args.size, args.floors, args.lifts)
    tag = f"mfpdp{args.size}_f{args.floors}_l{args.lifts}"
    log_dir = "logs/dual_exp"
    results = {}

    common = dict(
        batch_size=args.batch_size, val_batch_size=args.batch_size,
        train_data_size=128_000, val_data_size=10_000,
        optimizer_kwargs={"lr": args.lr},
    )

    # 1. POMO-floor baseline
    print(f"\n{'='*60}\n  [1/2] POMO-floor\n{'='*60}")
    p1 = AttentionModelPolicy(
        env_name="mfpdp", embed_dim=args.embed_dim,
        num_encoder_layers=6, normalization="instance", use_graph_context=False,
    )
    m1 = POMO(env, policy=p1, **common)
    results["POMO-floor"] = train_one(m1, f"pomo_floor_{tag}", args.epochs, log_dir)

    # 2. Dual-Granularity SAPN
    print(f"\n{'='*60}\n  [2/2] SAPN (Dual-Granularity)\n{'='*60}")
    p2 = SAPNPolicy(
        embed_dim=args.embed_dim, num_heads=8,
        num_encoder_layers=6, env_name="mfpdp",
        normalization="instance", use_graph_context=False,
    )
    m2 = SAPN(env, policy=p2, **common)
    results["SAPN-dual"] = train_one(m2, f"sapn_dual_{tag}", args.epochs, log_dir)

    # Summary
    diff = results["SAPN-dual"] - results["POMO-floor"]
    pct = abs(diff / results["POMO-floor"]) * 100
    sign = "+" if diff > 0 else ""
    print(f"\n{'='*60}")
    print(f"  RESULTS — {tag} ({args.epochs} epochs)")
    print(f"{'='*60}")
    for name, val in results.items():
        print(f"  {name:20s}: {val:.4f}")
    print(f"  SAPN-dual vs POMO-floor: {sign}{diff:.4f} ({pct:.1f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
