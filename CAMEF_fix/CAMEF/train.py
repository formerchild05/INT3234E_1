#!/usr/bin/env python3
"""Train the final-report CAMEF-return Full model on local files."""

import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
DATASET = REPO / "dataset"
MOMENT_RUNS = REPO / "exp/kaggle_moment_return_finetune"
RETURN_HASH = "aa6369f773b989feeada237230a7a718f9f06ba99f94821693a859037f8eb779"
CHECKPOINTS = {
    35: (
        "results_grouped_date_v3_verified/moment_indu_returns_grouped_date_ddp",
        "eccd7dede4234db63840c901789419079fec8e0f3d5be66a647982c8cda2e8ad",
        "final_20261204",
    ),
    70: (
        "horizon_70_140/h70/results/moment_indu_returns_h70_ddp",
        "2a56a03c70c233d132253e0b484a2a54dfb36fe7ed33fcd9128b2a89ceb47add",
        "final_return_h70_20261207",
    ),
    140: (
        "horizon_70_140/h140/results/moment_indu_returns_h140_ddp",
        "8c0076bfd584a6cf8d57cfa912515212d13267f2f7232465ee0147d9fe7cdeff",
        "final_return_h140_20261206",
    ),
}
SPLIT_DATES = {
    "train_end": "2016-12-22",
    "validation_start": "2016-12-29",
    "validation_end": "2019-01-17",
    "test_start": "2019-01-24",
}
BEST_METRICS = re.compile(
    r"Saving Best Model @ iter(\d+): Vali Combined Loss: [^,]+, "
    r"Vali MSE Loss: ([0-9.eE+-]+), Vali MAE Loss: ([0-9.eE+-]+)\n "
    r"Test Combined loss: [^,]+, Test MSE Loss: ([0-9.eE+-]+), "
    r"Test MAE Loss: ([0-9.eE+-]+)"
)


def split_counts(horizon):
    return {"train": 404 if horizon == 140 else 405, "validation": 134, "test": 135}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--horizon", type=int, choices=CHECKPOINTS, default=35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--moment-checkpoint", type=Path, help="Stage-1 return-MOMENT weights for the chosen horizon")
    parser.add_argument("--check-data", action="store_true", help="Check the split and one batch without loading models")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must contain distinct integers from 0 through 4294967295")
    return args


def add_common_arguments(parser):
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--event-dir", type=Path, default=DATASET / "events/processed_events_and_counterfactuals")
    parser.add_argument("--return-csv", type=Path, default=DATASET / "time-sersseries-returns/INDU.csv")
    parser.add_argument("--bert-model", help="RoBERTa model ID or local snapshot")
    parser.add_argument("--gpt-model", help="GPT-2 model ID or local snapshot")
    parser.add_argument("--moment-model", help="MOMENT model ID or local snapshot")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="New directory for outputs")


def configure_device(requested, check_data=False):
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and device != "cuda" and not check_data:
        raise SystemExit("CUDA is unavailable in the current PyTorch environment.")
    return device


def data_paths(args):
    event_dir = args.event_dir.expanduser().resolve()
    csv_path = args.return_csv.expanduser().resolve()
    if not event_dir.is_dir() or not csv_path.is_file():
        raise SystemExit(f"Missing event directory or return CSV: {event_dir}, {csv_path}")
    if sha256(csv_path) != RETURN_HASH:
        raise SystemExit(f"Return CSV does not match the final-report dataset: {csv_path}")
    return event_dir, csv_path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cached_model(model_id, cache):
    directory = DATASET / ".model_cache" / cache / ("models--" + model_id.replace("/", "--"))
    revision = directory / "refs/main"
    if revision.is_file():
        snapshot = directory / "snapshots" / revision.read_text().strip()
        if (snapshot / "config.json").is_file():
            return str(snapshot)
    return model_id


def build_dataset(event_dir, csv_path, horizon, batch_size):
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler

    from data.dataloader import event_set

    random.seed(20261129)
    np.random.seed(20261129)
    torch.manual_seed(20261129)
    # The existing loader looks up a series by basename. Isolate the
    # hash-verified CSV from any similarly named files beside it.
    with TemporaryDirectory(prefix="camef-return-data-") as temporary:
        (Path(temporary) / "INDU.csv").symlink_to(csv_path.resolve())
        dataset = event_set(
            horizon, horizon, event_id=0, series_id="INDU",
            event_dir=str(event_dir), series_dir=temporary, batch_size=batch_size,
            split_by_time=True, defer_split=True,
        )

    def event_date(item):
        return Path(item[0]).name[:8]

    dataset.data.sort(key=lambda item: (event_date(item), str(item[5]), item[0]))
    dates = {name: value.replace("-", "") for name, value in SPLIT_DATES.items()}
    splits = {
        "train": [item for item in dataset.data if event_date(item) <= dates["train_end"]],
        "validation": [
            item for item in dataset.data
            if dates["validation_start"] <= event_date(item) <= dates["validation_end"]
        ],
        "test": [item for item in dataset.data if event_date(item) >= dates["test_start"]],
    }
    assigned_days = set()
    for name, items in splits.items():
        split_days = {event_date(item) for item in items}
        if shared := assigned_days & split_days:
            raise ValueError(f"{name} shares event dates with another split: {sorted(shared)}")
        assigned_days.update(split_days)
    counts = {name: len(items) for name, items in splits.items()}
    expected = split_counts(horizon)
    if counts != expected or sum(counts.values()) != len(dataset.data):
        raise ValueError(f"Expected final-report split {expected}, got {counts} across {len(dataset.data)} events")

    train_items = splits["train"]
    scaler = StandardScaler().fit(np.concatenate(
        [item[3].numpy() for item in train_items] + [item[4].numpy() for item in train_items]
    ))
    dataset.scaler = scaler
    train_candidates = [
        (datetime.strptime(event_date(item), "%Y%m%d"), str(item[5]), item[0])
        for item in train_items
    ]
    negative_manifest = {}
    for item in dataset.data:
        anchor_date = datetime.strptime(event_date(item), "%Y%m%d")
        anchor_type = str(item[5])
        ranked = sorted(
            (candidate for candidate in train_candidates if candidate[1] != anchor_type),
            key=lambda candidate: (abs((candidate[0] - anchor_date).days), *candidate),
        )
        item[2] = [candidate[2] for candidate in ranked[:5]]
        if len(item[2]) != 5:
            raise ValueError(f"Expected five different-type train negatives for {item[0]}")
        negative_manifest[item[0]] = item[2]
        item.extend([
            torch.from_numpy(scaler.transform(item[3])),
            torch.from_numpy(scaler.transform(item[4])),
        ])

    dataset.train_set, dataset.train_loader = dataset.get_data(splits["train"], batch_size, num_workers=0)
    dataset.vali_set, dataset.vali_loader = dataset.get_data(splits["validation"], batch_size, num_workers=0)
    dataset.test_set, dataset.test_loader = dataset.get_data(splits["test"], batch_size, num_workers=0)
    return dataset, splits, negative_manifest


def create_model(args, horizon, feature_count):
    from model.CAMEF import CAMEF

    return CAMEF(
        bert=args.bert_model or cached_model("FacebookAI/roberta-base", "hf/hub"),
        gpt=args.gpt_model or cached_model("openai-community/gpt2", "hf/hub"),
        moment=args.moment_model or cached_model("AutonLab/MOMENT-1-large", "moment"),
        seq_len=horizon, pred_len=horizon, d=feature_count,
        window=500, stride=400, batch_size=args.batch_size,
    )


def train_seed(args, seed, dataset, checkpoint, seed_dir):
    import numpy as np
    import torch

    from model.CAMEF import train

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    started = time.monotonic()
    model = create_model(args, args.horizon, dataset.d)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = payload.get("moment_state_dict", payload)
    if len(state) != 222:
        raise ValueError(f"Expected 222 MOMENT tensors, found {len(state)}")
    model.moment_model.load_state_dict(state, strict=True)
    del state, payload

    train(model, dataset.train_loader, dataset.test_loader, dataset.vali_loader, args.epochs, str(seed_dir))
    matches = BEST_METRICS.findall((seed_dir / "log.txt").read_text(encoding="utf-8"))
    if not matches:
        raise RuntimeError(f"No validation-selected checkpoint for seed {seed}")
    best_epoch, valid_mse, valid_mae, logged_mse, logged_mae = matches[-1]
    model.load_model_combined(str(seed_dir / "best_model.pth"))
    metrics = evaluate_returns(model, dataset.test_loader, dataset.scaler, seed_dir / "test_predictions.npz")
    return {
        "seed": seed,
        "best_epoch": int(best_epoch),
        "validation_mse_scaled_sample_weighted": float(valid_mse),
        "validation_mae_scaled_sample_weighted": float(valid_mae),
        "test_mse_scaled_sample_weighted_logged": float(logged_mse),
        "test_mae_scaled_sample_weighted_logged": float(logged_mae),
        **metrics,
        "elapsed_seconds": time.monotonic() - started,
        "status": "complete",
    }


def evaluate_returns(model, loader, scaler, predictions_path):
    import numpy as np
    import torch

    from model.CAMEF import inverse_transform_channels_first

    model.eval()
    predictions, scaled_targets, raw_targets = [], [], []
    with torch.no_grad():
        for text, counterfactuals, negatives, _, target, sequence_scaled, target_scaled in loader:
            counterfactuals = list(map(list, zip(*counterfactuals)))
            negatives = list(map(list, zip(*negatives)))
            output = model.predict_batch_contrastive(text, counterfactuals, negatives, sequence_scaled)[0]
            predictions.append(output.detach().cpu().numpy())
            scaled_targets.append(target_scaled.numpy())
            raw_targets.append(target.numpy())
    pred_scaled = np.concatenate(predictions)
    truth_scaled = np.concatenate(scaled_targets)
    truth_raw = np.concatenate(raw_targets)
    pred_raw = inverse_transform_channels_first(pred_scaled, scaler)
    if not np.isfinite(pred_raw).all():
        raise RuntimeError("Non-finite return predictions")
    np.savez_compressed(predictions_path, prediction_return=pred_raw, truth_return=truth_raw)
    return {
        "test_mse_scaled_sample_weighted": float(np.mean((pred_scaled - truth_scaled) ** 2)),
        "test_mae_scaled_sample_weighted": float(np.mean(np.abs(pred_scaled - truth_scaled))),
        "test_mse_raw_return": float(np.mean((pred_raw - truth_raw) ** 2)),
        "test_mae_raw_return": float(np.mean(np.abs(pred_raw - truth_raw))),
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_moment_checkpoint(path, expected_hash, horizon):
    if not path.is_file():
        raise SystemExit(f"Missing H{horizon} checkpoint: {path}. Supply --moment-checkpoint.")
    actual_hash = sha256(path)
    if actual_hash == expected_hash:
        return actual_hash

    manifest = path.parent / "pretrain_protocol.json"
    if manifest.is_file():
        pretrain = json.loads(manifest.read_text(encoding="utf-8"))
        expected = {
            "status": "complete", "checkpoint_sha256": actual_hash,
            "csv_sha256": RETURN_HASH,
            "window": horizon, "split_dates": SPLIT_DATES,
        }
        if all(pretrain.get(key) == value for key, value in expected.items()):
            return actual_hash
    raise SystemExit(
        f"Expected final-report H{horizon} weights or a verified local INDU-return pretrain: {path}"
    )


def main():
    args = parse_args()
    device = configure_device(args.device, args.check_data)

    import pandas as pd
    import torch

    event_dir, csv_path = data_paths(args)

    checkpoint_dir, expected_checkpoint, revision = CHECKPOINTS[args.horizon]
    checkpoint = (args.moment_checkpoint or (
        MOMENT_RUNS / checkpoint_dir / "moment_indu_returns_shared_state.pth"
    )).expanduser().resolve()
    if not args.check_data:
        checkpoint_hash = check_moment_checkpoint(checkpoint, expected_checkpoint, args.horizon)
        if checkpoint_hash != expected_checkpoint:
            revision += "_local_moment"

    dataset, splits, negatives = build_dataset(event_dir, csv_path, args.horizon, args.batch_size)
    counts = split_counts(args.horizon)
    print(f"Final split: {counts}; {sum(map(len, negatives.values()))} train-only negatives.")
    if args.check_data:
        batch = next(iter(dataset.test_loader))
        print(f"Test batch OHLC shape: {tuple(batch[4].shape)}; device available: {device}")
        print(f"MOMENT checkpoint path: {checkpoint} ({'present' if checkpoint.is_file() else 'missing'}).")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or (SOURCE.parent / "outputs" / f"return_h{args.horizon}_{stamp}"))
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "status": "prepared", "audit_revision": revision, "event_order": "date,event_type,path",
        "device": device, "torch_version": str(torch.__version__), "series": "INDU",
        "representation": "clean four-channel OHLC simple returns", "d": dataset.d,
        "corrections": ["align FOMC from event_type 4 at 14:00"],
        "seq_len": args.horizon, "pred_len": args.horizon, "seeds": args.seeds,
        "batch_size": args.batch_size, "epochs": args.epochs,
        "return_csv_sha256": RETURN_HASH, "moment_checkpoint_sha256": checkpoint_hash,
        "moment_stage1_split": "same grouped-date boundaries as downstream",
        "corrected_source_hashes": {
            f"CAMEF/{name}": sha256(SOURCE / name)
            for name in ("model/CAMEF.py", "data/dataloader.py")
        },
        "split_counts": counts, "split_dates": SPLIT_DATES,
        "scaler_fit": f"raw input+target rows from the {counts['train']} train events only",
        "scaler_mean": dataset.scaler.mean_.tolist(), "scaler_scale": dataset.scaler.scale_.tolist(),
        "negative_policy": "deterministic five closest different-type summaries, all from train membership",
        **{name: [item[0] for item in items] for name, items in splits.items()},
        "negative_manifest": negatives,
    }
    write_json(output / "protocol.json", protocol)
    print(f"Training H{args.horizon} on {device}. Outputs: {output}", flush=True)

    rows = []
    for seed in args.seeds:
        print(f"Starting seed {seed}", flush=True)
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir()
        row = train_seed(args, seed, dataset, checkpoint, seed_dir)
        write_json(seed_dir / "run.json", row)
        rows.append(row)
        results_tmp = output / "results.tmp"
        pd.DataFrame(rows).sort_values("seed").to_csv(results_tmp, index=False)
        results_tmp.replace(output / "results.csv")
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"Seed {seed}: raw-return MSE {row['test_mse_raw_return']:.9g}, MAE {row['test_mae_raw_return']:.9g}")
    protocol["status"] = "complete"
    write_json(output / "protocol.json", protocol)


if __name__ == "__main__":
    main()
