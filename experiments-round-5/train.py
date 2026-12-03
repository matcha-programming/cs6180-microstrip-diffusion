"""Train one DeepONet configuration under the Round 3/4 optimizer protocol.

Protocol, shared with the Round 4 U-Nets: 220,500 AdamW updates (500 epochs of batch 16),
warmup + cosine learning rate, EMA 0.999, gradient clipping at 1, masked MSE on the
channel-standardized field. The loss uses every valid pixel of every design (no pixel
sampling). The best EMA checkpoint is selected by global masked field MSE on all validation
designs after every epoch. Test splits are never loaded here.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from common import (CONFIGS, DEFAULT_DATA, NAMES, X_HI, X_LO, GridData, Schedule, ScheduleSpec, build, dump, full_scores,
                    predict_standardized, provenance, save_checkpoint, setup, sha, sync, tensors, validation_mse)


def check_scaling(path):
    with h5py.File(path, "r") as f:
        if "x_lo" in f.attrs and not (np.allclose(f.attrs["x_lo"], X_LO) and np.allclose(f.attrs["x_hi"], X_HI)):
            raise ValueError("Dataset input scaling differs from the constants used for trace geometry")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue from OUTPUT/last.pt at the next epoch")
    parser.add_argument("--schedule", choices=NAMES, default="warmup-cosine")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max-train-hours", type=float, default=7.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=6180)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cpu" and not args.smoke:
        parser.error("CPU is reserved for --smoke")
    if args.schedule == "constant":
        args.warmup_epochs = 0
    net = dict(CONFIGS[args.config])
    if args.smoke:
        args.epochs, args.batch_size = 2, 2
        net.update(width=16, depth=2, rank=min(net["rank"], 3))
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("Output exists; use a new directory or --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    check_scaling(args.data)

    device = setup(args.seed, args.device)
    data = GridData(args.data, ("train", "val"), device)
    if args.smoke:
        data.splits = {k: v[:4] for k, v in data.splits.items()}
    field_mean, field_std = data.statistics()
    mean, std = tensors(field_mean, field_std, device)
    steps_per_epoch = math.ceil(len(data.splits["train"]) / args.batch_size)
    max_updates = steps_per_epoch * args.epochs
    warmup = 0 if args.schedule == "constant" else min(args.warmup_epochs * steps_per_epoch, max_updates - 2)
    scheduler = Schedule(ScheduleSpec(args.schedule, max_updates, warmup, args.lr, args.min_lr))

    model = build(net, seed=args.seed).to(device)
    if net["style"] == "pod":
        train = data.batch(data.splits["train"])
        standardized = ((train["u"] - mean) / std) * (~train["mask"])[:, None]
        scale = model.fit_basis(standardized.reshape(len(standardized), 2, -1))
        del train, standardized
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    val_rows = data.splits["val"]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({
        "experiment": "deeponet-" + args.config, "network": net, "schedule_config": asdict(scheduler.spec),
        "max_updates": max_updates, "parameters": sum(p.numel() for p in model.parameters()),
        "smoke_test_only": args.smoke, "field_mean": field_mean.tolist(), "field_std": field_std.tolist(),
        "normalization_fit": "valid training pixels only", "data_sha256": sha(args.data),
        "split_hashes": data.split_hashes(),
        "objective": "masked MSE on the channel-standardized field over every valid pixel",
        "precision": "float32", "ema_decay": .999, "gradient_clip": 1.0, "weight_decay": 0.,
        "selection": "global masked field MSE (clipped to [-1, 1], masked pixels zero) on all validation designs, every epoch",
        **provenance(device)})
    if net["style"] == "pod":
        config["pod_fit"] = "per-channel POD of standardized training fields (masked pixels zero), exact via the Gram matrix"
        config["pod_mode_scales_first5"] = scale[:, :5].tolist()
    if args.smoke:
        config["smoke_note"] = "CPU fixture run; not a result"

    epoch, best, elapsed = 1, float("inf"), 0.
    if args.resume:
        last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
        for key in ("config", "network", "schedule_config", "seed", "batch_size", "data_sha256", "field_mean",
                    "field_std", "source_sha256"):
            if last["config"][key] != config[key]:
                raise ValueError(f"Resume protocol mismatch: {key}")
        model.load_state_dict(last["model"])
        ema.load_state_dict(last["ema"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        epoch, best, elapsed = last["epoch"] + 1, last["best"], last["elapsed"]
        np.random.set_state(last["numpy_rng"])
        torch.set_rng_state(last["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in last["cuda_rng"]])
        config["resumed_from_epoch"] = last["epoch"]
    dump(args.output / "config.json", config)

    def weights(at_epoch, value):
        return {"model": ema.state_dict(), "config": config, "epoch": at_epoch, "updates": scheduler.completed,
                "validation_masked_mse": value}

    sync(device)
    begin = time.perf_counter()
    reason = "updates"
    with (args.output / "history.jsonl").open("a", buffering=1) as history:
        if not (args.output / "best.pt").exists():
            best = validation_mse(ema, data, val_rows, mean, std)
            save_checkpoint(args.output / "best.pt", weights(0, best))
            history.write(json.dumps({"event": "initial_validation", "epoch": 0, "validation_mse": best}) + "\n")
        while scheduler.completed < max_updates:
            if elapsed + time.perf_counter() - begin >= args.max_train_hours * 3600:
                reason = "training_budget"
                break
            model.train()
            order = np.random.permutation(data.splits["train"])
            losses, lrs = [], []
            for start in range(0, len(order), args.batch_size):
                batch = data.batch(order[start:start + args.batch_size])
                valid = (~batch["mask"])[:, None]
                target = ((batch["u"] - mean) / std) * valid
                error = (predict_standardized(model, batch) - target).square() * valid
                loss = error.sum() / (valid.sum() * 2).clamp_min(1)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                lrs.append(scheduler.apply(optimizer))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                with torch.no_grad():
                    for averaged, current in zip(ema.parameters(), model.parameters()):
                        averaged.lerp_(current, .001)
                scheduler.advance()
                losses.append(loss.item())
                if scheduler.completed >= max_updates:
                    break
            value = validation_mse(ema, data, val_rows, mean, std)
            row = {"epoch": epoch, "updates": scheduler.completed, "train_loss": float(np.mean(losses)),
                   "lr_first": lrs[0], "lr_last": lrs[-1], "validation_mse": value}
            if value < best:
                best = value
                save_checkpoint(args.output / "best.pt", weights(epoch, value))
            sync(device)
            row["total_train_seconds"] = elapsed + time.perf_counter() - begin
            history.write(json.dumps(row, allow_nan=False) + "\n")
            print("DEEPONET_EPOCH", json.dumps(row), flush=True)
            save_checkpoint(args.output / "last.pt", {
                "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "config": config, "epoch": epoch, "best": best,
                "elapsed": row["total_train_seconds"], "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
            epoch += 1

    duration = elapsed + time.perf_counter() - begin
    chosen = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    ema.load_state_dict(chosen["model"])
    scores, _, _ = full_scores(ema, data, val_rows, mean, std)
    dump(args.output / "validation.json", {
        "smoke_test_only": args.smoke, "stop_reason": reason, "total_train_seconds": duration,
        "updates": scheduler.completed, "target_updates": max_updates, "best_epoch": chosen["epoch"],
        "best_sha256": sha(args.output / "best.pt"), "scores": scores})
    dump(args.output / "complete.json", {"status": "complete" if scheduler.completed == max_updates else "incomplete",
                                         "smoke_test_only": args.smoke, "updates": scheduler.completed,
                                         "target_updates": max_updates})
    print("DEEPONET_TRAIN_COMPLETE", str(args.output), json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
