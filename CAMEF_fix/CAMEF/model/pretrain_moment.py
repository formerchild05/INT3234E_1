#!/usr/bin/env python3
"""Adapt MOMENT by reconstructing masked OHLC patches on local time series."""

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

# Allow running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import REPO, RETURN_HASH, SPLIT_DATES, cached_model, configure_device, sha256, write_json


CHANNELS = ["Open", "High", "Low", "Close"]
PATCH_LENGTH = 8
INDU_TRANSITION = "2013-07-09 10:55:00"
INDU_PRICE_HASH = "b510782406399e2c8285f60cb098d9d338f6453e5ac3123324ef51b040cfa791"
AUTHOR_INDU_STATE = REPO / "exp/kaggle_input_nambimnh/INDU_moment_state_dict.pth"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Input CSV with date and Open,High,Low,Close")
    parser.add_argument("--window", type=int, choices=(35, 70, 140), default=35)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--moment-model", help="MOMENT foundation model ID or snapshot path")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-checkpoint", type=Path, help="Initial CAMEF-compatible MOMENT shared state")
    initialization.add_argument("--foundation-only", action="store_true", help="Initialize from the foundation model only")
    parser.add_argument("--output-dir", type=Path, help="New folder for the shared checkpoint and protocol")
    parser.add_argument("--check-data", action="store_true", help="Validate and count windows without loading MOMENT")
    args = parser.parse_args()
    if min(args.stride, args.batch_size, args.epochs, args.patience) < 1:
        parser.error("Stride, batch size, epochs and patience must be positive")
    if not 0 < args.mask_ratio < 1 or args.mask_ratio * (args.window // PATCH_LENGTH) < 1:
        parser.error("Mask ratio must be below 1 and hide at least one complete patch per sample")
    if not args.learning_rate > 0 or not args.weight_decay >= 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid learning rate, weight decay or seed")
    return args


class Windows:
    def __init__(self, values, starts, size):
        self.values = values
        self.starts = starts
        self.size = size

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        import torch

        start = self.starts[index]
        return torch.from_numpy(self.values[start:start + self.size].T.copy())


def load_windows(csv_path, size, stride, *, known_indu):
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(csv_path, usecols=["date", *CHANNELS])
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("CSV timestamps must be present, unique and sorted")
    values = frame[CHANNELS].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("CSV contains non-finite OHLC values")

    days = dates.dt.normalize()
    cutoffs = {name: pd.Timestamp(value) for name, value in SPLIT_DATES.items()}
    partitions = {
        "train": days.le(cutoffs["train_end"]),
        "validation": days.between(cutoffs["validation_start"], cutoffs["validation_end"]),
        "test": days.ge(cutoffs["test_start"]),
    }
    train_values = values[partitions["train"]]
    if len(train_values) < size:
        raise ValueError(f"Need at least {size} training bars")
    mean = train_values.mean(axis=0, dtype=np.float64)
    std = train_values.std(axis=0, dtype=np.float64)
    if (std <= 0).any():
        raise ValueError("All training channels must have nonzero standard deviation")
    scaled = ((values.astype(np.float64) - mean) / std).astype(np.float32)

    datasets, metadata = {}, {}
    for name, selection in partitions.items():
        starts = np.arange(0, int(selection.sum()) - size + 1, stride, dtype=np.int64)
        if known_indu:
            invalid = np.flatnonzero(dates[selection].eq(INDU_TRANSITION).to_numpy())
            for index in invalid:
                starts = starts[(starts > index) | (starts + size <= index)]
        if not len(starts):
            raise ValueError(f"No usable {name} windows with size {size} and stride {stride}")
        datasets[name] = Windows(scaled[selection], starts, size)
        metadata[name] = {
            "rows": int(selection.sum()),
            "windows": len(starts),
            "first_day": days[selection].iloc[0].date().isoformat(),
            "last_day": days[selection].iloc[-1].date().isoformat(),
        }
    return datasets, metadata, mean.tolist(), std.tolist()


def build_model(model_path, initialization, mask_ratio):
    import torch
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        model_path,
        model_kwargs={
            "task_name": "reconstruction",
            "freeze_encoder": False,
            "freeze_embedder": False,
            "freeze_head": False,
            "enable_gradient_checkpointing": True,
            "mask_ratio": mask_ratio,
        },
    )
    model.init()
    if model.patch_len != PATCH_LENGTH or model.config.patch_stride_len != PATCH_LENGTH:
        raise ValueError(f"Expected MOMENT patches and patch stride of {PATCH_LENGTH}")
    if initialization:
        payload = torch.load(initialization, map_location="cpu", weights_only=True, mmap=True)
        state = payload.get("moment_state_dict", payload)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if set(missing) != {"head.linear.weight", "head.linear.bias"} or unexpected:
            raise ValueError(f"Incompatible shared initial state: missing={missing}, unexpected={unexpected}")
    # MOMENT gives T5 inputs_embeds directly, bypassing its token table.
    model.encoder.embed_tokens.weight.requires_grad_(False)
    return model


def masked_error(model, batch):
    import torch
    from torch.nn import functional as F

    size = batch.shape[-1]
    padded = F.pad(batch, (0, -size % PATCH_LENGTH))
    input_mask = torch.zeros((len(batch), padded.shape[-1]), dtype=torch.long, device=batch.device)
    input_mask[:, :size] = 1
    mask = model.mask_generator.generate_mask(x=padded, input_mask=input_mask)
    reconstructed = model(x_enc=padded, input_mask=input_mask, mask=mask).reconstruction
    complete_size = size // PATCH_LENGTH * PATCH_LENGTH
    hidden = (1 - mask[:, None, :complete_size]).expand(-1, batch.shape[1], -1)
    error = (reconstructed[:, :, :complete_size].float() - padded[:, :, :complete_size]).square()
    return (error * hidden).sum(), hidden.sum()


def run_epoch(model, loader, device, *, optimizer=None, amp_scaler=None, seed=0):
    import torch

    training = optimizer is not None
    model.train(training)
    total_error = torch.zeros((), dtype=torch.float64, device=device)
    total_hidden = torch.zeros((), dtype=torch.int64, device=device)
    rng_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices, enabled=not training), torch.set_grad_enabled(training):
        if not training:
            torch.manual_seed(seed)
        for step, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                error, hidden = masked_error(model, batch.to(device))
                loss = error / hidden.clamp_min(1)
            if training:
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                amp_scaler.step(optimizer)
                amp_scaler.update()
                if step % 100 == 0:
                    print(f"Train batch {step}/{len(loader)} masked MSE {loss.item():.8g}", flush=True)
            total_error += error.detach().double()
            total_hidden += hidden
    if not total_hidden.item() or not torch.isfinite(total_error).item():
        raise RuntimeError("Masked reconstruction produced no masked points or a non-finite loss")
    return (total_error / total_hidden).item()


def save_checkpoint(path, state):
    import torch

    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def main():
    args = parse_args()
    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")
    csv_hash = sha256(csv_path)
    # Identify the released experiment inputs by contents even when renamed.
    known_indu = csv_hash in {RETURN_HASH, INDU_PRICE_HASH}
    datasets, split_metadata, mean, std = load_windows(
        csv_path, args.window, args.stride, known_indu=known_indu
    )
    manifest = {
        "status": "prepared",
        "csv": str(csv_path),
        "csv_sha256": csv_hash,
        "split_dates": SPLIT_DATES,
        "splits": split_metadata,
        "window": args.window,
        "stride": args.stride,
        "channels": CHANNELS,
        "train_mean": mean,
        "train_std": std,
    }
    print({name: info["windows"] for name, info in split_metadata.items()}, flush=True)
    if args.check_data:
        for name, info in split_metadata.items():
            print(name, info)
        return

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    device = torch.device(configure_device(args.device))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    initialization = args.init_checkpoint
    if initialization is None and not args.foundation_only and known_indu and AUTHOR_INDU_STATE.is_file():
        initialization = AUTHOR_INDU_STATE
    if initialization:
        initialization = initialization.expanduser().resolve(strict=True)
    model_path = args.moment_model or cached_model("AutonLab/MOMENT-1-large", "moment")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"moment_{args.csv.stem.lower()}_h{args.window}"
    output_dir = (args.output_dir or REPO / "CAMEF_fix/outputs" / f"{name}_{stamp}").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "pretrain_protocol.json"
    manifest.update(
        model=model_path, device=str(device), seed=args.seed, mask_ratio=args.mask_ratio,
        epochs=args.epochs, batch_size=args.batch_size, patience=args.patience,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        init_checkpoint_sha256=sha256(initialization) if initialization else None,
    )
    write_json(manifest_path, manifest)
    loaders = {
        split: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=split == "train",
            pin_memory=device.type == "cuda",
        )
        for split, dataset in datasets.items()
    }
    model = build_model(model_path, initialization, args.mask_ratio).to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    amp_scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    best_path = output_dir / "best_reconstruction.pth"
    best = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], device, optimizer=optimizer, amp_scaler=amp_scaler)
        valid_loss = run_epoch(model, loaders["validation"], device, seed=args.seed + 10000)
        record = {"epoch": epoch, "train_masked_mse": train_loss, "validation_masked_mse": valid_loss}
        history.append(record)
        print(record, flush=True)
        if valid_loss < best:
            best, best_epoch = valid_loss, epoch
            save_checkpoint(best_path, {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()})
        write_json(output_dir / "history.json", history)
        if epoch - best_epoch >= args.patience:
            break

    del optimizer
    state = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    test_loss = run_epoch(model, loaders["test"], device, seed=args.seed + 20000)
    shared = {key: tensor for key, tensor in state.items() if key.startswith(("patch_embedding.", "encoder."))}
    checkpoint = output_dir / f"{name}_shared_state.pth"
    save_checkpoint(checkpoint, {"moment_state_dict": shared})
    manifest.update(
        status="complete", checkpoint_sha256=sha256(checkpoint), best_epoch=best_epoch,
        test_masked_mse=test_loss, shared_tensors=len(shared),
    )
    write_json(manifest_path, manifest)
    print(f"Shared MOMENT checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
