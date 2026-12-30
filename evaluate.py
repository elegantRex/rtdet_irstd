"""Evaluate a complete RTDet checkpoint on the official test split."""

import argparse
import json
from pathlib import Path

from rtdet.engine import evaluate, load_detector, make_loader, save_json, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, help="Write aggregate metrics to this JSON file")
    parser.add_argument("--predictions", type=Path, help="Write per-image detections and counts")
    args = parser.parse_args()
    device = setup(args.device)
    model, info = load_detector(args.weights, device)
    loader = make_loader(
        args.data_root, "test", info["size"], args.batch_size, args.workers, device
    )
    metrics = evaluate(model, loader, device, predictions=args.predictions)
    result = {**info, **metrics}
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
