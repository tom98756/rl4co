"""Quick validation experiments for MFPDP on rl4co.

Experiment 1: Value of partition (floor) information
  - POMO-base:  coords only (no floor info)
  - POMO-floor: coords + floor + node type (MFPDPInitEmbedding)

Usage:
    python run_quick_exp.py [--mode base|floor|both] [--size 20] [--epochs 15]
"""

import argparse, os, time
import torch
import torch.nn as nn
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar

from rl4co.envs import MFPDPEnv
from rl4co.models.zoo.am import AttentionModelPolicy
from rl4co.models.zoo.pomo import POMO


class CoordsOnlyInitEmbedding(nn.Module):
    """Baseline embedding: only (x,y) coordinates, no floor/type info."""
    def __init__(self, embed_dim, linear_bias=True):
        super().__init__()
        self.init_embed = nn.Linear(2, embed_dim, linear_bias)

    def forward(self, td):
        return self.init_embed(td["locs"])


def make_env(num_pd=20, num_floor=3, num_lift=3):
    return MFPDPEnv(generator_params={
        "num_pd_loc": num_pd,
        "num_lift_loc": num_lift,
        "num_floor": num_floor,
    })


def make_model(env, embed_dim=128, num_layers=6, lr=1e-4,
               batch_size=512, train_data_size=128_000, val_data_size=10_000):
    policy = AttentionModelPolicy(
        env_name="mfpdp",
        embed_dim=embed_dim,
        num_encoder_layers=num_layers,
        normalization="instance",
        use_graph_context=False,
    )
    return POMO(
        env,
        policy=policy,
        batch_size=batch_size,
        val_batch_size=batch_size,
        train_data_size=train_data_size,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": lr},
    )


def train(model, name, max_epochs=15, log_dir="logs/quick_exp"):
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(log_dir, name, "checkpoints"),
        filename="best-{epoch}-{val/reward:.4f}",
        monitor="val/reward",
        mode="max",
        save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu",
        devices=1,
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
    print(f"\n[{name}] Done in {elapsed/60:.1f} min, best val reward: {ckpt_cb.best_model_score:.4f}")
    return ckpt_cb.best_model_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["base", "floor", "both"], default="both")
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
    results = {}

    if args.mode in ("base", "both"):
        print(f"\n{'='*60}\n  POMO-base (coords only) — {tag}\n{'='*60}")
        m = make_model(env, embed_dim=args.embed_dim, lr=args.lr, batch_size=args.batch_size)
        m.policy.encoder.init_embedding = CoordsOnlyInitEmbedding(args.embed_dim)
        results["base"] = train(m, f"pomo_base_{tag}", args.epochs)

    if args.mode in ("floor", "both"):
        print(f"\n{'='*60}\n  POMO-floor (coords+floor+type) — {tag}\n{'='*60}")
        m = make_model(env, embed_dim=args.embed_dim, lr=args.lr, batch_size=args.batch_size)
        results["floor"] = train(m, f"pomo_floor_{tag}", args.epochs)

    if len(results) == 2:
        diff = results["floor"] - results["base"]
        pct = abs(diff / results["base"]) * 100
        print(f"\n{'='*60}")
        print(f"  RESULTS — {tag} ({args.epochs} epochs)")
        print(f"{'='*60}")
        print(f"  POMO-base  (no floor):   {results['base']:.4f}")
        print(f"  POMO-floor (with floor): {results['floor']:.4f}")
        print(f"  Improvement:             {diff:.4f} ({pct:.1f}%)")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
