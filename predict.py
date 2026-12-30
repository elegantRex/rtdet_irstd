"""Run RTDet on one infrared image without annotations."""

import argparse
import json
from pathlib import Path

import torch

from rtdet.data import load_image, preprocess
from rtdet.engine import decode, load_detector, save_json, setup


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    device = setup(args.device)
    model, info = load_detector(args.weights, device)
    x, inverse = preprocess(load_image(args.image), info["size"])
    response = model(x[None].to(device))[0]
    points, scores = decode(response, inverse)
    detections = [
        dict(x=float(x), y=float(y), score=float(score))
        for (x, y), score in zip(points, scores)
        if x != 0 or y != 0
    ]
    result = dict(image=args.image.name, detections=detections)
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
