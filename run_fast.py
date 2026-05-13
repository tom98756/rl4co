"""Fast parallel experiments with pre-generated data.

Pre-generates all training/val data once, then runs experiments in parallel
using CUDA_VISIBLE_DEVICES to isolate GPU memory.

Usage:
    python run_fast.py
"""

import argparse, os, time, subprocess, sys
import torch

from rl4co.envs import MFPDPEnv


def pregenerate(size, floors, lifts, train_n=64000, val_n=10000, seed=42):
    """Pre-generate and save datasets."""
    tag = f"mfpdp{size}_f{floors}_l{lifts}"
    data_dir = f"data/{tag}"
    os.makedirs(data_dir, exist_ok=True)

    env = MFPDPEnv(generator_params={
        "num_pd_loc": size, "num_lift_loc": lifts, "num_floor": floors,
    })

    torch.manual_seed(seed)
    print(f"Generating {tag}: train={train_n}, val={val_n}...")
    t0 = time.time()
    train_td = env.generator(batch_size=[train_n])
    val_td = env.generator(batch_size=[val_n])
    torch.save(train_td, f"{data_dir}/train.pt")
    torch.save(val_td, f"{data_dir}/val.pt")
    print(f"  Done in {time.time()-t0:.1f}s → {data_dir}/")
    return data_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    configs = [
        {"size": 20, "floors": 3, "lifts": 3},
        {"size": 20, "floors": 5, "lifts": 4},
        {"size": 50, "floors": 4, "lifts": 4},
    ]

    models = ["pomo_base", "pomo_floor", "sapn_dual"]

    # Step 1: Pre-generate all datasets
    print("=" * 60)
    print("  Step 1: Pre-generating datasets")
    print("=" * 60)
    data_dirs = {}
    for cfg in configs:
        tag = f"mfpdp{cfg['size']}_f{cfg['floors']}_l{cfg['lifts']}"
        data_dirs[tag] = pregenerate(**cfg)

    # Step 2: Launch experiments — 3 at a time (one per config)
    print("\n" + "=" * 60)
    print("  Step 2: Launching experiments")
    print("=" * 60)

    procs = []
    for cfg in configs:
        tag = f"mfpdp{cfg['size']}_f{cfg['floors']}_l{cfg['lifts']}"
        bs = args.batch_size if cfg["size"] <= 20 else 256
        for model in models:
            cmd = [
                sys.executable, "run_single_fast.py",
                "--model", model,
                "--data_dir", data_dirs[tag],
                "--size", str(cfg["size"]),
                "--floors", str(cfg["floors"]),
                "--lifts", str(cfg["lifts"]),
                "--epochs", str(args.epochs),
                "--batch_size", str(bs),
                "--embed_dim", str(args.embed_dim),
                "--lr", str(args.lr),
            ]
            log_path = f"logs/fast/{model}_{tag}.log"
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log_f = open(log_path, "w")
            p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT,
                                 cwd=os.getcwd())
            procs.append((f"{model}_{tag}", p, log_f))
            print(f"  Launched {model}_{tag} (PID {p.pid})")

    print(f"\n  Total: {len(procs)} experiments running in parallel")

    # Step 3: Wait for all
    print("\n" + "=" * 60)
    print("  Step 3: Waiting for completion...")
    print("=" * 60)

    t0 = time.time()
    for name, p, log_f in procs:
        p.wait()
        log_f.close()
        elapsed = time.time() - t0
        print(f"  [{elapsed/60:.0f}m] {name} finished (exit={p.returncode})")

    # Step 4: Collect results
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)

    for cfg in configs:
        tag = f"mfpdp{cfg['size']}_f{cfg['floors']}_l{cfg['lifts']}"
        print(f"\n  --- {tag} ---")
        for model in models:
            log_path = f"logs/fast/{model}_{tag}.log"
            # Extract best val reward from log
            try:
                with open(log_path) as f:
                    for line in f:
                        if "best val reward" in line:
                            print(f"  {model:20s}: {line.strip()}")
            except:
                print(f"  {model:20s}: ERROR (check {log_path})")

    print(f"\n  Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
