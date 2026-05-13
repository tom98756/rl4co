"""Single-experiment runner with data reuse (no per-epoch regeneration).

Usage:
    python run_single_fast.py --model pomo_floor --epochs 15 --batch_size 512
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
from rl4co.models.zoo.sapn.topolite_encoder import TopoLiteEncoder


class CoordsOnlyInitEmbedding(nn.Module):
    def __init__(self, embed_dim, linear_bias=True):
        super().__init__()
        self.init_embed = nn.Linear(2, embed_dim, linear_bias)
    def forward(self, td):
        return self.init_embed(td["locs"])


class FastPOMO(POMO):
    """POMO with data reuse — skip per-epoch data regeneration."""
    def on_train_epoch_end(self):
        pass  # keep the same dataset across epochs


class FastSAPN(SAPN):
    """SAPN with data reuse."""
    def on_train_epoch_end(self):
        pass


class FastSAPNAux(SAPN):
    """SAPN with data reuse + auxiliary topo loss injected via calculate_loss."""
    def on_train_epoch_end(self):
        pass

    def calculate_loss(self, td, batch, policy_out, reward=None, log_likelihood=None):
        """Standard POMO loss + auxiliary topo distance prediction loss."""
        out = super().calculate_loss(td, batch, policy_out, reward, log_likelihood)

        aux_loss = getattr(self.policy.encoder, 'aux_loss', torch.tensor(0.0))
        if aux_loss.requires_grad:
            out["loss"] = out["loss"] + aux_loss
        self.log("train/aux_loss", aux_loss.detach(), prog_bar=False)
        return out

    def calculate_loss(self, td, batch, policy_out, reward=None, log_likelihood=None):
        out = super().calculate_loss(td, batch, policy_out, reward, log_likelihood)
        # Add auxiliary loss from topo encoder
        encoder = self.policy.encoder
        if hasattr(encoder, 'aux_loss') and encoder.aux_loss.requires_grad:
            out["loss"] = out["loss"] + encoder.aux_loss
            out["aux_loss"] = encoder.aux_loss.detach()
        return out


def make_env(num_pd, num_floor, num_lift):
    return MFPDPEnv(generator_params={
        "num_pd_loc": num_pd, "num_lift_loc": num_lift, "num_floor": num_floor,
    })


def build_model(model_name, env, embed_dim, ff_hidden, lr, batch_size, train_size, val_size):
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
        return FastPOMO(env, policy=p, **common)

    elif model_name == "pomo_floor":
        p = AttentionModelPolicy(
            env_name="mfpdp", embed_dim=embed_dim,
            num_encoder_layers=6, normalization="instance", use_graph_context=False,
        )
        return FastPOMO(env, policy=p, **common)

    elif model_name == "sapn_dual":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="parallel",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "sapn_inject":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="inject",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "sapn_struct":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="struct",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name in ("hba_a", "hba_b"):
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type=model_name, region_dim=16,
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "topo":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="topo",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "dscma":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="dscma", topo_dim=64,
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "topo_v2":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="topo_v2",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "data":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="data",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "sohra":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="sohra",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hcaa":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hcaa",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "eaha":
        num_hubs = env.generator.num_lift_loc
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="eaha", num_hubs=num_hubs,
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmp":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmp",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv2":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv2",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "floormask":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="floormask",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmptopo":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmptopo",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv3":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv3",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv4":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv4",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv5":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv5",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv5nb":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv5nb",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hrmpv6":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hrmpv6",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "tahr":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="tahr",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "tahrv2":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="tahrv2",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "v5nb_single":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="v5nb_single",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "hga":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="hga",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "srope":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="srope",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "srope_hr":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="srope_hr",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "srope_pure":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="srope_pure",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "srope_v2":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="srope_v2",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "srope_v3":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="srope_v3",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "ssd":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="ssd",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "ssd_v2":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="ssd_v2",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "ssd_lite":
        p = SAPNPolicy(
            embed_dim=embed_dim, num_heads=8,
            num_encoder_layers=6, env_name="mfpdp",
            normalization="instance", use_graph_context=False,
            encoder_type="ssd_lite",
        )
        return FastSAPN(env, policy=p, **common)

    elif model_name == "topo_lite":
        from rl4co.models.nn.env_embeddings import env_init_embedding
        init_emb = env_init_embedding("mfpdp", {"embed_dim": embed_dim})
        encoder = TopoLiteEncoder(
            embed_dim=embed_dim, topo_dim=32, num_heads=8,
            num_layers=6, normalization="instance", ff_hidden=512,
            init_embedding=init_emb, aux_weight=0.1,
        )
        from rl4co.models.zoo.am.decoder import AttentionModelDecoder
        from rl4co.models.common.constructive.autoregressive import AutoregressivePolicy
        decoder = AttentionModelDecoder(
            embed_dim=embed_dim, num_heads=8,
            env_name="mfpdp", use_graph_context=False,
        )
        policy = AutoregressivePolicy(
            encoder=encoder, decoder=decoder, env_name="mfpdp",
        )
        return FastSAPNAux(env, policy=policy, **common)

    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["pomo_base", "pomo_floor", "sapn_dual", "sapn_inject", "sapn_struct", "hba_a", "hba_b", "topo", "dscma", "topo_lite", "topo_v2", "data", "sohra", "hcaa", "eaha", "hrmp", "hrmpv2", "floormask", "hrmptopo", "hrmpv3", "hrmpv4", "hrmpv5", "hrmpv5nb", "hrmpv6", "tahr", "tahrv2", "v5nb_single", "hga", "srope", "srope_hr", "srope_pure", "srope_v2", "srope_v3", "ssd", "ssd_v2", "ssd_lite"])
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--floors", type=int, default=3)
    parser.add_argument("--lifts", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--ff_hidden", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train_size", type=int, default=64000)
    parser.add_argument("--val_size", type=int, default=10000)
    parser.add_argument("--log_dir", type=str, default="logs/fast")
    args = parser.parse_args()

    tag = f"mfpdp{args.size}_f{args.floors}_l{args.lifts}"
    name = f"{args.model}_{tag}"
    log_dir = args.log_dir

    env = make_env(args.size, args.floors, args.lifts)
    model = build_model(args.model, env, args.embed_dim, args.ff_hidden, args.lr,
                        args.batch_size, args.train_size, args.val_size)

    nparams = sum(p.numel() for p in model.parameters())
    print(f"[{name}] params={nparams:,}, epochs={args.epochs}, bs={args.batch_size}, train={args.train_size}")

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(log_dir, name, "ckpt"),
        filename="best-{epoch}-{val/reward:.4f}",
        monitor="val/reward", mode="max", save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator="gpu", devices=1,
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
    print(f"\n[{name}] DONE in {elapsed/60:.1f} min | best val reward: {score:.4f}")


if __name__ == "__main__":
    main()
