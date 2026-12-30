"""Train the full RTDet model from scratch with a benchmark-specific recipe."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from rtdet import RTDet
from rtdet.engine import evaluate, make_loader, save_json, setup

RECIPES = {
    "sirst4": dict(size=[512, 512], lr=0.005, target_weight=1.5, ema_decay=0.0),
    "uavb": dict(size=[640, 640], lr=0.002, target_weight=1.0, ema_decay=0.99),
}


def learning_rate(step, batches, config):
    """One epoch of linear warmup, followed by step-wise cosine decay."""
    peak = config["lr"]
    if step < batches:
        return peak * (0.001 + 0.999 * step / max(batches - 1, 1))
    progress = (step - batches) / max((config["epochs"] - 1) * batches - 1, 1)
    floor = config["min_lr"]
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def prps_losses(output, targets, target_weight):
    truth = torch.stack([t["heatmap"] for t in targets]).to(output["response"].device)
    weights = 1 + (target_weight - 1) * truth.clamp(0, 1)
    mass = weights.sum((1, 2, 3))

    def criterion(prediction):
        error = (prediction.float() - truth).square()
        return 2 * ((weights * error).sum((1, 2, 3)) / mass).mean()

    main = criterion(output["response"])
    auxiliary = torch.stack([criterion(view) for view in output["view_responses"]]).mean()
    return main, auxiliary


@torch.no_grad()
def update_ema(ema, model, decay):
    source, shadow = model.state_dict(), ema.state_dict()
    names = [k for k, v in shadow.items() if v.is_floating_point()]
    torch._foreach_lerp_([shadow[k] for k in names], [source[k] for k in names], 1 - decay)
    for name, value in shadow.items():
        if not value.is_floating_point():
            value.copy_(source[name])


def train_epoch(model, ema, optimizer, loader, device, config, epoch, best):
    model.train()
    seen = 0
    total = main_sum = aux_sum = 0.0
    start = time.monotonic()
    offset = (epoch - 1) * len(loader)
    bar = tqdm(loader, desc=f"RTDet {epoch}/{config['epochs']}", dynamic_ncols=True)
    for step, (x, targets) in enumerate(bar):
        lr = learning_rate(offset + step, len(loader), config)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        results = model(x.to(device, non_blocking=True), return_details=True)
        main, aux = prps_losses(results, targets, config["target_weight"])
        loss = main + config["view_loss_weight"] * aux
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
        loss.backward()
        optimizer.step()
        if ema is not None:
            update_ema(ema, model, config["ema_decay"])

        total += loss.item() * len(x)
        main_sum += main.item() * len(x)
        aux_sum += aux.item() * len(x)
        seen += len(x)
        bar.set_postfix(
            loss=f"{total/seen:.6f}", lr=f"{lr:.2g}", bestF1=f"{best:.2%}" if best >= 0 else "--"
        )
        if config["smoke"]:
            break
    return dict(
        epoch=epoch,
        train_loss=total / seen,
        main_loss=main_sum / seen,
        view_loss=aux_sum / seen,
        lr_start=learning_rate(offset, len(loader), config),
        lr_end=lr,
        train_images=seen,
        train_seconds=time.monotonic() - start,
    )


def rng_state(loaders, device):
    # Store only tensors and Python primitives so weights_only=True also works on last.pth.
    kind, values, pos, has_gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, values.tolist(), pos, has_gauss, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        loaders=[loader.generator.get_state() for loader in loaders],
    )


def restore_rng(state, loaders, device):
    random.setstate(state["python"])
    kind, values, *tail = state["numpy"]
    np.random.set_state((kind, np.array(values, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    for loader, rng in zip(loaders, state["loaders"]):
        loader.generator.set_state(rng)


def atomic_save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=RECIPES, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, help="Total schedule length (default 230, smoke 1)")
    p.add_argument("--resume", action="store_true", help="Continue from OUTPUT/last.pth")
    p.add_argument(
        "--stop-after-epoch", type=int, help="Pause at this epoch without rescaling the LR"
    )
    p.add_argument("--smoke", action="store_true", help="Use only one batch per split per epoch")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 230
    if args.batch_size < 1 or args.workers < 0 or args.epochs < 1:
        p.error("Expected positive batch size and epochs, and nonnegative workers.")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        p.error("--stop-after-epoch must fall within the training schedule.")
    return args


def main():
    args = parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory or use --resume for {out}")
    device = setup(args.device, args.seed)
    config = dict(
        dataset=args.dataset,
        **RECIPES[args.dataset],
        batch_size=args.batch_size,
        workers=args.workers,
        epochs=args.epochs,
        device=str(device),
        seed=args.seed,
        weight_decay=1e-4,
        min_lr=1e-5,
        view_loss_weight=0.1,
        smoke=args.smoke,
        sigmas=list(RTDet.sigmas),
    )
    model = RTDet().to(device)
    config["parameters"] = sum(p.numel() for p in model.parameters())
    loaders = [
        make_loader(
            args.data_root, split, config["size"], args.batch_size, args.workers, device, args.seed
        )
        for split in ("train", "test")
    ]
    train, test = loaders
    config["data_sha256"] = {
        name: hashlib.sha256((args.data_root / name).read_bytes()).hexdigest()
        for name in ("annotations/annotations.json", "img_idx/train.txt", "img_idx/test.txt")
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False) if config["ema_decay"] else None
    selected = model if ema is None else ema
    first, best, best_epoch = 1, -1.0, 0
    if args.resume:
        state = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(
                "Resume requires the same training options, annotations and split files."
            )
        model.load_state_dict(state["train_model"])
        if ema is not None:
            ema.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["epoch"] + 1
        best, best_epoch = state["best_F1"], state["best_epoch"]
        restore_rng(state["rng"], loaders, device)
    limit = args.stop_after_epoch or args.epochs
    if first > limit:
        print(f"Already completed epoch {first - 1}.")
        return
    save_json(out / "config.json", config)
    print(
        f"RTDet | {args.dataset} | {config['parameters']:,} parameters | "
        f"{len(train.dataset)} train / {len(test.dataset)} test | seed {args.seed}",
        flush=True,
    )
    if args.smoke:
        print("SMOKE TEST ONLY. Metrics cover one batch per split.", flush=True)
    for epoch in range(first, limit + 1):
        row = train_epoch(model, ema, optimizer, train, device, config, epoch, best)
        raw = evaluate(model, test, device, smoke=args.smoke)
        if ema is None:
            metrics = raw
        else:
            row["raw_evaluation"] = raw
            metrics = evaluate(ema, test, device, smoke=args.smoke)
        improved = metrics["F1"] > best
        if improved:
            best, best_epoch = metrics["F1"], epoch
        row.update(evaluation=metrics, best_F1=best, best_epoch=best_epoch)
        checkpoint = dict(
            model=selected.state_dict(),
            epoch=epoch,
            config=config,
            weight_variant="raw" if ema is None else "ema",
            evaluation=metrics,
        )
        if improved:
            atomic_save(out / "best_f1.pth", checkpoint)
        checkpoint.update(
            train_model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=rng_state(loaders, device),
            best_F1=best,
            best_epoch=best_epoch,
        )
        atomic_save(out / "last.pth", checkpoint)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            f"Epoch {epoch} | test Pre {metrics['Pre']:.2%}  Rec {metrics['Rec']:.2%}  "
            f"F1 {metrics['F1']:.2%}  Fa x 1e8 {metrics['Fa']*1e8:.2f}  "
            f"TP/FP/FN {metrics['TP']}/{metrics['FP']}/{metrics['FN']} | "
            f"best {best:.2%} at epoch {best_epoch}",
            flush=True,
        )


if __name__ == "__main__":
    main()
