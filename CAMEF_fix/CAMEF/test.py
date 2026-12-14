#!/usr/bin/env python3
"""Evaluate a trained CAMEF-return Full checkpoint on the final-report test split."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from train import (
    CHECKPOINTS,
    RETURN_HASH,
    add_common_arguments,
    build_dataset,
    configure_device,
    create_model,
    data_paths,
    evaluate_returns,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Combined CAMEF checkpoint, such as best_model.pth")
    parser.add_argument("--horizon", type=int, choices=CHECKPOINTS, help="Defaults to the training protocol or 35")
    return parser.parse_args()


def event_key(path):
    return Path(*Path(path).parts[-3:]).as_posix()


def verify_test_data(protocol, splits, scaler):
    if not protocol:
        return
    if protocol["return_csv_sha256"] != RETURN_HASH:
        raise SystemExit("Checkpoint protocol uses a different return CSV.")
    for name, items in splits.items():
        if [event_key(item[0]) for item in items] != list(map(event_key, protocol[name])):
            raise SystemExit(f"Checkpoint protocol uses different {name} events or ordering.")
    if (scaler.mean_.tolist() != protocol["scaler_mean"]
            or scaler.scale_.tolist() != protocol["scaler_scale"]):
        raise SystemExit("Checkpoint protocol uses a different fitted scaler.")


def main():
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not (checkpoint.parent / "tokenizer").is_dir():
        raise SystemExit(f"Keep the trained tokenizer beside its checkpoint: {checkpoint.parent / 'tokenizer'}")

    protocol_path = checkpoint.parent.parent / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.is_file() else None
    horizon = args.horizon or (protocol["pred_len"] if protocol else 35)
    if horizon not in CHECKPOINTS or (protocol and (protocol["seq_len"], protocol["pred_len"]) != (horizon, horizon)):
        raise SystemExit(f"Horizon {horizon} does not match the checkpoint's training configuration.")

    device = configure_device(args.device)
    event_dir, csv_path = data_paths(args)
    dataset, splits, _ = build_dataset(event_dir, csv_path, horizon, args.batch_size)
    verify_test_data(protocol, splits, dataset.scaler)
    model = create_model(args, horizon, dataset.d)
    model.load_model_combined(str(checkpoint))

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_dir or checkpoint.parent / f"evaluation_{timestamp}"
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    metrics = evaluate_returns(model, dataset.test_loader, dataset.scaler, output / "test_predictions.npz")
    write_json(output / "metrics.json", {
        "checkpoint": str(checkpoint),
        "horizon": horizon,
        "test_events": len(splits["test"]),
        "device": device,
        **metrics,
    })
    print(f"Raw return MSE: {metrics['test_mse_raw_return']:.9g}, MAE: {metrics['test_mae_raw_return']:.9g}")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
