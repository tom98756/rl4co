"""Single-experiment runner. Launch multiple instances in parallel.

Usage:
    python run_single.py --model pomo_floor --tag mfpdp20_f3_l3 --epochs 15
    python run_single.py --model sapn_dual --tag mfpdp20_f3_l3 --epochs 15
    python run_single.py --model pomo_base --tag mfpdp20_f3_l3 --epochs 15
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


def make_env(num_pd, num_floor, num_lift):
    return MFPDPEnv(generator_params={
        "num_pd_loc": num_pd, "num_lift_loc": num_lift, "num_floor": num_floor,
    })


def build_model(model_name, env, embed_dim, lr, batch_size, train_size, val_size):
    common = dict(
        batch_size=batch_size, val_batch_size=batch_size,
        train_data_size=train_size, val_data_size=val_size,
        optimizer_kwargs={"lr": lr},
    )
    if model_name == "pomo_base":
        p = AttentionModelPolicy(
            env_name="mfpdp", embed_dim=embed_dim,
            num_encoder_layers=6, normalization="instance", use_graph_context=False,
        )
        p.encoder.init_embedding = CoordsOnlyInitEmbedding(embed_dim)
        return POMO(env, policy=p, **common)

    elif model_name == "pomo_floor":
        p = AttentionModelPolicy(
            env_name="mfpdp", embed_dim=embed_dim,
            num_encoder_layers=6, normalization="instance", use_graph_context=False,
        )
        return POMO(env, policy=p, **common)

    elif model_name == "sapn_dual":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
        )
        return SAPN(env, policy=p, **common)

    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["pomo_base", "pomo_floor", "sapn_dual"])
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--floors", type=int, default=3)
    parser.add_argument("--lifts", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train_size", type=int, default=128_000)
    parser.add_argument("--val_size", type=int, default=10_000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--log_dir", type=str, default="logs/parallel")
    args = parser.parse_args()

    tag = f"mfpdp{args.size}_f{args.floors}_l{args.lifts}"
    name = f"{args.model}_{tag}"
    env = make_env(args.size, args.floors, args.lifts)
    model = build_model(args.model, env, args.embed_dim, args.lr,
                        args.batch_size, args.train_size, args.val_size)

    nparams = sum(p.numel() for p in model.parameters())
    print(f"[{name}] params={nparams:,}, epochs={args.epochs}, bs={args.batch_size}")

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(args.log_dir, name, "ckpt"),
        filename="best-{epoch}-{val/reward:.4f}",
        monitor="val/reward", mode="max", save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator="gpu", devices=[args.gpu],
        precision="16-mixed",
        callbacks=[ckpt_cb, RichProgressBar()],
        default_root_dir=os.path.join(args.log_dir, name),
        gradient_clip_val=1.0,
        logger=pl.loggers.CSVLogger(args.log_dir, name=name),
        num_sanity_val_steps=0,
    )
    t0 = time.time()
    trainer.fit(model)
    elapsed = time.time() - t0
    score = ckpt_cb.best_model_score
    print(f"\n[{name}] DONE in {elapsed/60:.1f} min | best val reward: {score:.4f}")


if __name__ == "__main__":
    main()
