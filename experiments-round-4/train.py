"""Train a residual model on top of the frozen 4R U-Net.

--arm diffusion   Arm A: conditional DDPM on r = u − u_4R (Experiment 6 architecture, 4R base).
--arm regression  Arm B: the same network, zero noisy planes and t = 0, predicting r directly.
--arm flow        Arm C: residual flow matching (rectified flow) with the same network and condition.
--arm single      Control: one position U-Net trained the 4R way (no base model) under this protocol.
--arm single-symmetric  The single control with the mirror symmetry built in: the field-unit output is
                  symmetrized (E_y odd, E_z even in y) before the loss and at prediction.
--arm flow-direct Control for arm C: the same network and flow objective on the full field, with
                  zero condition planes, so the 4R base is never used.

All arms share the Round 3 optimizer protocol and select their best EMA checkpoint by
generated-field MSE on validation. Test splits are never loaded here.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from common import (DEFAULT_DATA, NAMES, Direct, Residual, ResidualData, Schedule, ScheduleSpec, dump, field_scores, legacy,
                    make_model, masked_epsilon_objective, mirror_symmetric_rows, predict_regression, predict_single,
                    provenance, sample_flow, sample_residual, save_checkpoint, setup, sha, single_output, sync, tensors,
                    validation_rows)

GENERATIVE = ("diffusion", "flow", "flow-direct")
FLOW = ("flow", "flow-direct")
SINGLE = ("single", "single-symmetric")


def subset_rows(rows, fraction, seed=2026):
    """A fixed subset of the training rows. Subsets are nested: a smaller fraction is a prefix of the
    same permutation, so 25% of the designs are contained in the 50% subset."""
    if fraction >= 1:
        return rows
    order = np.random.default_rng(seed).permutation(rows)
    return np.sort(order[:max(1, math.ceil(fraction * len(rows)))])


@torch.inference_mode()
def noise_validation(model, data, transform, alpha, device, batch_size):
    """Diagnostic only; fixed timesteps and noise every call (see docs/validation-audit-20261129.md)."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(9137)
    total, count = 0., 0
    rows = data.splits["val"]
    for start in range(0, len(rows), batch_size):
        batch = data.batch(rows[start:start + batch_size], device)
        valid = (~batch["mask"])[:, None]
        target = transform.target(batch)
        t = torch.randint(len(alpha), (len(target),), device=device, generator=generator)
        noise = torch.randn(target.shape, device=device, generator=generator) * valid
        a = alpha[t, None, None, None]
        pred = model((a.sqrt() * target + (1 - a).sqrt() * noise) * valid, t, batch["x"], transform.condition(batch))
        total += float(((pred - noise).square() * valid).sum())
        count += int(valid.sum()) * 2
    return total / count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["diffusion", "regression", "flow", "flow-direct", *SINGLE], required=True)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--base-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue from OUTPUT/last.pt at the next epoch")
    parser.add_argument("--schedule", choices=NAMES, default="warmup-cosine")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Train on a fixed nested subset of the training designs with the same update budget")
    parser.add_argument("--validation-interval", type=int,
                        help="Deterministic arms: validate every N epochs (default round(1 / train-fraction))")
    parser.add_argument("--max-train-hours", type=float, default=6.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=36)
    parser.add_argument("--seed", type=int, default=6180)
    parser.add_argument("--field-interval", type=int, default=20, help="Generative arms only; deterministic arms use --validation-interval")
    parser.add_argument("--validation-count", type=int, default=128, help="Generative field-selection panel size")
    parser.add_argument("--field-steps", type=int, default=50)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cpu" and not args.smoke:
        parser.error("CPU is reserved for --smoke")
    if args.schedule == "constant":
        args.warmup_epochs = 0
    if args.smoke:
        args.epochs, args.field_interval, args.field_steps, args.validation_count, args.batch_size = 2, 1, 2, 2, 2
        args.base = min(args.base, 8)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("Output exists; use a new directory or --resume")
    args.output.mkdir(parents=True, exist_ok=True)

    device = setup(args.seed, args.device)
    data = ResidualData(args.data, args.base_predictions)
    if args.smoke:
        data.splits = {k: v[:4] for k, v in data.splits.items()}
    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be in (0, 1]")
    # The update budget is that of the full training split, so a smaller subset gets more epochs.
    full_steps = math.ceil(len(data.splits["train"]) / args.batch_size)
    data.splits["train"] = subset_rows(data.splits["train"], args.train_fraction)
    if args.arm == "single-symmetric" and not all(mirror_symmetric_rows(data, data.splits[s]) for s in ("train", "val")):
        parser.error("single-symmetric needs mirror-symmetric y grids and masks")
    interval = args.validation_interval or max(1, round(1 / args.train_fraction))
    field_mean, field_std = data.statistics("field")
    residual_mean, residual_std = data.statistics("residual")
    transform = Residual(*tensors(field_mean, field_std, device), *tensors(residual_mean, residual_std, device))
    if args.arm == "flow-direct":
        transform = Direct(*tensors(field_mean, field_std, device))
    panel = validation_rows(data, args.validation_count) if args.arm in GENERATIVE else data.splits["val"]
    max_updates = full_steps * args.epochs
    warmup = 0 if args.schedule == "constant" else min(args.warmup_epochs * full_steps, max_updates - 2)
    scheduler = Schedule(ScheduleSpec(args.schedule, max_updates, warmup, args.lr, args.min_lr))

    model = (make_model("paired", args.base) if args.arm in SINGLE
             else legacy.ConditionalUNet(residual=True, base=args.base)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    alpha = legacy.schedule(device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({
        "experiment": "residual-4r-" + args.arm, "schedule_config": asdict(scheduler.spec), "max_updates": max_updates,
        "train_designs": len(data.splits["train"]), "validation_interval_epochs": interval,
        "train_subset_sha256": hashlib.sha256(np.asarray(data.splits["train"], np.int64).tobytes()).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters()), "smoke_test_only": args.smoke,
        "field_mean": field_mean.tolist(), "field_std": field_std.tolist(),
        "residual_mean": residual_mean.tolist(), "residual_std": residual_std.tolist(),
        "normalization_fit": "valid training pixels only", "base_predictions_sha256": sha(args.base_predictions),
        "base_checkpoint_sha256": data.base_attrs["checkpoint_sha256"], "data_sha256": sha(args.data),
        "split_hashes": data.fields.split_hashes(), "selection_rows": [int(r) for r in panel],
        "network": ("experiments-round-2/support.py PositionUNet (the 4R backbone): 2 zero field planes + 2 fixed position planes"
                    if args.arm in SINGLE else
                    "experiments/remaining/models.py ConditionalUNet(residual=True): input = 2 standardized field planes + 2 zero planes (no base)"
                    if args.arm == "flow-direct" else
                    "experiments/remaining/models.py ConditionalUNet(residual=True): input = 2 residual planes + 2 standardized 4R planes"),
        "objective": {"diffusion": "masked epsilon MSE on the standardized residual, 1,000 linear steps",
                      "regression": "masked MSE on the standardized residual; zero noisy planes, t = 0",
                      "flow": "masked velocity MSE, rectified flow x_t = (1-t) noise + t residual, t ~ U(0,1), time input t*999",
                      "flow-direct": "as flow, but on the standardized field with zero condition planes; base model unused",
                      "single": "masked MSE on the standardized field; zero field planes, t = 0; base model unused",
                      "single-symmetric": "as single, but the field-unit output is mirror-symmetrized (E_y odd, E_z even in y) "
                                          "before the loss and at prediction"}[args.arm],
        "precision": "float32", "ema_decay": .999, "gradient_clip": 1.0,
        "selection": ("global masked field MSE, fixed validation panel, draw seed 6180, field-steps sampler steps, every field-interval epochs"
                      if args.arm in GENERATIVE else "global masked field MSE on all validation designs, every epoch"),
        **provenance(device)})
    if args.smoke:
        config["smoke_note"] = "CPU fixture run; not a result"

    epoch, best_field, best_noise, elapsed = 1, float("inf"), float("inf"), 0.
    if args.resume:
        last = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
        for key in ("arm", "schedule_config", "base", "seed", "batch_size", "data_sha256", "base_predictions_sha256",
                    "residual_mean", "residual_std", "source_sha256"):
            if last["config"][key] != config[key]:
                raise ValueError(f"Resume protocol mismatch: {key}")
        model.load_state_dict(last["model"])
        ema.load_state_dict(last["ema"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        epoch, best_field, best_noise, elapsed = last["epoch"] + 1, last["best_field"], last["best_noise"], last["elapsed"]
        np.random.set_state(last["numpy_rng"])
        torch.set_rng_state(last["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in last["cuda_rng"]])
        config["resumed_from_epoch"] = last["epoch"]
    dump(args.output / "config.json", config)

    def predictor(net, steps=None):
        steps = steps or args.field_steps
        if args.arm == "diffusion":
            return lambda batch, ids, seed: sample_residual(net, batch, ids, 6180 if seed is None else seed,
                                                            transform, alpha, steps)
        if args.arm in FLOW:
            return lambda batch, ids, seed: sample_flow(net, batch, ids, 6180 if seed is None else seed, transform, steps)
        if args.arm in SINGLE:
            return lambda batch, ids, seed: predict_single(net, batch, transform.field_mean, transform.field_std,
                                                           symmetric=args.arm == "single-symmetric")
        return lambda batch, ids, seed: predict_regression(net, batch, transform)

    def weights(at_epoch):
        return {"model": ema.state_dict(), "config": config, "epoch": at_epoch, "updates": scheduler.completed}

    sync(device)
    begin = time.perf_counter()
    reason = "updates"
    with (args.output / "history.jsonl").open("a", buffering=1) as history:
        if not (args.output / "best-field.pt").exists():
            value = field_scores(predictor(ema), data, panel, device, args.batch_size)
            best_field = value["masked_mse_global"]
            save_checkpoint(args.output / "best-field.pt", weights(0))
            history.write(json.dumps({"event": "initial_field_validation", "epoch": 0, "field": value}) + "\n")
        while scheduler.completed < max_updates:
            if elapsed + time.perf_counter() - begin >= args.max_train_hours * 3600:
                reason = "training_budget"
                break
            model.train()
            order = np.random.permutation(data.splits["train"])
            losses, lrs = [], []
            for start in range(0, len(order), args.batch_size):
                batch = data.batch(order[start:start + args.batch_size], device)
                target = transform.target(batch)
                condition = transform.condition(batch)
                if args.arm == "single":
                    valid = (~batch["mask"])[:, None]
                    target = ((batch["u"] - transform.field_mean) / transform.field_std) * valid
                    zeros = torch.zeros_like(target)
                    t = torch.zeros(len(target), device=device, dtype=torch.long)
                    loss, _, _ = masked_epsilon_objective(model(zeros, t, batch["x"]), target, batch["mask"], alpha[t])
                elif args.arm == "single-symmetric":
                    valid = (~batch["mask"])[:, None]
                    target = ((batch["u"] - transform.field_mean) / transform.field_std) * valid
                    output = (single_output(model, batch, transform.field_mean, transform.field_std, symmetric=True)
                              - transform.field_mean) / transform.field_std
                    t = torch.zeros(len(target), device=device, dtype=torch.long)
                    loss, _, _ = masked_epsilon_objective(output, target, batch["mask"], alpha[t])
                elif args.arm in FLOW:
                    valid = (~batch["mask"])[:, None]
                    noise = torch.randn_like(target) * valid
                    tf = torch.rand(len(target), device=device)
                    x_t = ((1 - tf)[:, None, None, None] * noise + tf[:, None, None, None] * target) * valid
                    loss, _, _ = masked_epsilon_objective(model(x_t, tf * 999, batch["x"], condition), target - noise,
                                                          batch["mask"], alpha[torch.zeros_like(tf, dtype=torch.long)])
                elif args.arm == "diffusion":
                    valid = (~batch["mask"])[:, None]
                    t = torch.randint(1000, (len(target),), device=device)
                    noise = torch.randn_like(target) * valid
                    a = alpha[t, None, None, None]
                    noisy = (a.sqrt() * target + (1 - a).sqrt() * noise) * valid
                    loss, _, _ = masked_epsilon_objective(model(noisy, t, batch["x"], condition), noise, batch["mask"], alpha[t])
                else:
                    zeros = torch.zeros_like(target)
                    t = torch.zeros(len(target), device=device, dtype=torch.long)
                    loss, _, _ = masked_epsilon_objective(model(zeros, t, batch["x"], condition), target, batch["mask"], alpha[t])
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
            row = {"epoch": epoch, "updates": scheduler.completed, "train_loss": float(np.mean(losses)),
                   "lr_first": lrs[0], "lr_last": lrs[-1], "field": None}
            if args.arm == "diffusion":
                row["validation_noise_mse"] = noise_validation(ema, data, transform, alpha, device, args.batch_size)
                if row["validation_noise_mse"] < best_noise:
                    best_noise = row["validation_noise_mse"]
                    save_checkpoint(args.output / "best-noise.pt", weights(epoch))
            due = epoch % (args.field_interval if args.arm in GENERATIVE else interval) == 0
            if due or scheduler.completed >= max_updates:
                row["field"] = field_scores(predictor(ema), data, panel, device, args.batch_size)
                if row["field"]["masked_mse_global"] < best_field:
                    best_field = row["field"]["masked_mse_global"]
                    save_checkpoint(args.output / "best-field.pt", weights(epoch))
            sync(device)
            row["total_train_seconds"] = elapsed + time.perf_counter() - begin
            history.write(json.dumps(row, allow_nan=False) + "\n")
            print("RESIDUAL_EPOCH", json.dumps(row), flush=True)
            if interval == 1 or due or scheduler.completed >= max_updates:  # subsets: save with validation
                save_checkpoint(args.output / "last.pt", {
                    "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "config": config, "epoch": epoch, "best_field": best_field,
                    "best_noise": best_noise, "elapsed": row["total_train_seconds"], "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
            epoch += 1

    duration = elapsed + time.perf_counter() - begin
    validation = {"smoke_test_only": args.smoke, "stop_reason": reason, "total_train_seconds": duration,
                  "updates": scheduler.completed, "target_updates": max_updates, "checkpoints": {}}
    confirm_begin = time.perf_counter()
    names = ("best-field", "best-noise") if args.arm == "diffusion" else ("best-field",)
    for name in names:
        path = args.output / f"{name}.pt"
        if not path.exists():
            continue
        chosen = torch.load(path, map_location="cpu", weights_only=False)
        ema.load_state_dict(chosen["model"])
        if args.arm in GENERATIVE:
            step_list = (2, 3) if args.smoke else (20, 50)
            seeds = (6180,) if args.smoke else (6180, 6181, 6182)
            scores = {str(s): field_scores(predictor(ema, s), data, data.splits["val"], device, args.batch_size, seeds)
                      for s in step_list}
        else:
            scores = {"deterministic": field_scores(predictor(ema), data, data.splits["val"], device, args.batch_size)}
        validation["checkpoints"][name] = {"epoch": chosen["epoch"], "sha256": sha(path), "scores": scores}
    validation["full_validation_seconds"] = time.perf_counter() - confirm_begin
    dump(args.output / "validation.json", validation)
    dump(args.output / "complete.json", {"status": "complete" if scheduler.completed == max_updates else "incomplete",
                                         "smoke_test_only": args.smoke, "updates": scheduler.completed,
                                         "target_updates": max_updates})
    print("RESIDUAL_TRAIN_COMPLETE", str(args.output), flush=True)


if __name__ == "__main__":
    main()
