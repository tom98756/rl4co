"""Three-way comparison: POMO-base vs POMO-floor vs SAPN on MFPDP.

Usage:
    python run_comparison.py [--size 20] [--epochs 15] [--batch_size 512]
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


class CoordsOnlyInitEmbedding(nn.Module):
    def __init__(self, embed_dim, linear_bias=True):
        super().__init__()
        self.init_embed = nn.Linear(2, embed_dim, linear_bias)

    def forward(self, td):
        return self.init_embed(td["locs"])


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
    parser.add_argument("--train_size", type=int, default=128_000)
    parser.add_argument("--val_size", type=int, default=10_000)
    args = parser.parse_args()

    env = make_env(args.size, args.floors, args.lifts)
    tag = f"mfpdp{args.size}_f{args.floors}_l{args.lifts}"
    log_dir = "logs/comparison"
    results = {}

    common = dict(
        batch_size=args.batch_size, val_batch_size=args.batch_size,
        train_data_size=args.train_size, val_data_size=args.val_size,
        optimizer_kwargs={"lr": args.lr},
    )

    # --- 1. POMO-base (coords only) ---
    print(f"\n{'='*60}\n  [1/3] POMO-base (coords only)\n{'='*60}")
    p1 = AttentionModelPolicy(
        env_name="mfpdp", embed_dim=args.embed_dim,
        num_encoder_layers=6, normalization="instance", use_graph_context=False,
    )
    p1.encoder.init_embedding = CoordsOnlyInitEmbedding(args.embed_dim)
    m1 = POMO(env, policy=p1, **common)
    results["POMO-base"] = train_one(m1, f"pomo_base_{tag}", args.epochs, log_dir)

    # --- 2. POMO-floor (coords + floor + type) ---
    print(f"\n{'='*60}\n  [2/3] POMO-floor (coords + floor)\n{'='*60}")
    p2 = AttentionModelPolicy(
        env_name="mfpdp", embed_dim=args.embed_dim,
        num_encoder_layers=6, normalization="instance", use_graph_context=False,
    )
    m2 = POMO(env, policy=p2, **common)
    results["POMO-floor"] = train_one(m2, f"pomo_floor_{tag}", args.epochs, log_dir)

    # --- 3. SAPN (ours) ---
    print(f"\n{'='*60}\n  [3/3] SAPN (Structure-Aware)\n{'='*60}")
    p3 = SAPNPolicy(
        embed_dim=args.embed_dim, num_heads=8,
        num_encoder_layers=6, env_name="mfpdp",
        normalization="instance", use_graph_context=False,
    )
    m3 = SAPN(env, policy=p3, **common)
    results["SAPN"] = train_one(m3, f"sapn_{tag}", args.epochs, log_dir)

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  RESULTS — {tag} ({args.epochs} epochs)")
    print(f"{'='*60}")
    best_name = max(results, key=results.get)
    for name, val in results.items():
        marker = " <-- best" if name == best_name else ""
        print(f"  {name:20s}: {val:.4f}{marker}")
    base = results["POMO-base"]
    for name in ["POMO-floor", "SAPN"]:
        diff = results[name] - base
        pct = abs(diff / base) * 100
        print(f"  {name} vs base: {diff:+.4f} ({pct:.1f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
