"""Command-line tools: ``opentrace-ml <command> --help``.

Commands
--------
``rdd2022-split``        Deterministic train/validation split of RDD2022 annotations.
``predict-detections``   Run an MMDetection/RTMDet checkpoint over images (needs mmdet).
``evaluate-detections``  Per-class precision/recall/F1 and COCO-style AP for predictions.
``lastmile-demo``        Plan, track and audit one fictional delivery, offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath

from .evaluation import average_precision, per_class_detection_metrics
from .models import BoundingBox, Detection
from .vision import read_pascal_voc

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _country(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    return parts[0] if len(parts) > 1 else "unknown"


def split_annotations(
    root: Path, *, validation_fraction: float, seed: int
) -> dict[str, object]:
    """Hash each annotation's relative path so the split never changes between runs.

    Membership depends only on the file path and seed, so adding new files does
    not move existing ones between train and validation.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    files = sorted(root.rglob("*.xml"))
    if not files:
        raise ValueError(f"No Pascal VOC XML annotations found below {root}")
    train: list[str] = []
    validation: list[str] = []
    counts: Counter[tuple[str, str]] = Counter()
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256(f"{seed}:{relative}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        split = "validation" if bucket < validation_fraction else "train"
        (validation if split == "validation" else train).append(relative)
        counts[(_country(path, root), split)] += 1
    countries = sorted({country for country, _ in counts})
    return {
        "root": str(root),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "train": train,
        "validation": validation,
        "counts": {
            country: {split: counts[(country, split)] for split in ("train", "validation")}
            for country in countries
        },
    }


def frame_key(frame_id: str) -> str:
    """Return the key that joins annotations to predictions for one image.

    ``predict-detections`` writes the image file name (``Japan_000042.jpg``);
    RDD2022 annotations name the same file in ``<filename>``, and annotations
    without that element fall back to their stem (``Japan_000042``). Dropping
    any directory and a known image extension makes all three agree.
    """

    path = PurePosixPath(frame_id.replace("\\", "/"))
    return path.stem if path.suffix.lower() in IMAGE_SUFFIXES else path.name


def _keyed(item: Detection) -> Detection:
    if item.frame_id is None:
        return item
    return replace(item, frame_id=frame_key(item.frame_id))


def load_ground_truth(paths: Sequence[Path]) -> tuple[list[Detection], frozenset[str]]:
    """Read annotations; return their boxes and the key of every selected image.

    The frame set includes annotations with no objects, so predictions on
    negative images are scored as false positives instead of being dropped.
    """

    detections: list[Detection] = []
    frames: set[str] = set()
    for path in paths:
        frame_id, boxes = read_pascal_voc(path)
        frames.add(frame_key(frame_id))
        detections.extend(_keyed(item) for item in boxes)
    return detections, frozenset(frames)


def load_predictions(path: Path) -> list[Detection]:
    """Read ``[{"frame_id", "label", "confidence", "bbox": [xmin, ymin, xmax, ymax]}]``."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError("Predictions must be a JSON list of detection objects")
    detections = []
    for number, record in enumerate(records):
        try:
            box = record["bbox"]
            detections.append(
                Detection(
                    label=str(record["label"]),
                    confidence=float(record["confidence"]),
                    bbox=BoundingBox(*(float(value) for value in box)),
                    timestamp_seconds=0.0,
                    frame_id=str(record["frame_id"]),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid prediction record {number}: {error}") from error
    return detections


def evaluation_report(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    *,
    iou_threshold: float,
    confidence_threshold: float,
    frames: Collection[str] | None = None,
) -> dict[str, object]:
    """Score predictions on the selected frames; ignore and count the rest.

    ``frames`` lists every selected image, including those with no ground-truth
    boxes; by default it is the frames that have at least one box. Frame IDs
    are compared with :func:`frame_key`.
    """

    ground_truth = [_keyed(item) for item in ground_truth]
    selected = (
        {item.frame_id for item in ground_truth}
        if frames is None
        else {frame_key(frame) for frame in frames}
    )
    keyed = [_keyed(item) for item in predictions]
    predictions = [item for item in keyed if item.frame_id in selected]
    unknown = {item.frame_id for item in keyed if item.frame_id not in selected}
    return {
        "ground_truth_boxes": len(ground_truth),
        "predicted_boxes": len(predictions),
        "frames": len(selected),
        "predictions_for_unknown_frames": len(unknown),
        "ignored_predicted_boxes": len(keyed) - len(predictions),
        "operating_point": {
            "iou_threshold": iou_threshold,
            "confidence_threshold": confidence_threshold,
            "per_label": per_class_detection_metrics(
                ground_truth,
                predictions,
                iou_threshold=iou_threshold,
                confidence_threshold=confidence_threshold,
            ).as_dict(),
        },
        "average_precision": average_precision(ground_truth, predictions).as_dict(),
    }


def _write(payload: object, output: Path | None) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False)
    if output is None:
        print(text)
    else:
        output.write_text(text + "\n", encoding="utf-8")


def _split_command(args: argparse.Namespace) -> None:
    _write(
        split_annotations(args.root, validation_fraction=args.validation_fraction, seed=args.seed),
        args.output,
    )


def _evaluate_command(args: argparse.Namespace) -> None:
    if args.split:
        split = json.loads(args.split.read_text(encoding="utf-8"))
        paths = [args.annotations / name for name in split[args.subset]]
    else:
        paths = sorted(args.annotations.rglob("*.xml"))
    if not paths:
        raise SystemExit("No annotation files selected")
    ground_truth, frames = load_ground_truth(paths)
    _write(
        evaluation_report(
            ground_truth,
            load_predictions(args.predictions),
            iou_threshold=args.iou,
            confidence_threshold=args.confidence,
            frames=frames,
        ),
        args.output,
    )


def _predict_command(args: argparse.Namespace) -> None:
    from .detectors import RTMDetDetector

    detector = RTMDetDetector.from_config(
        args.config,
        args.checkpoint,
        [name.strip() for name in args.class_names.split(",") if name.strip()],
        device=args.device,
        confidence_threshold=args.confidence,
    )
    images = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    records = []
    for image in images:
        for item in detector.predict(image, frame_id=image.name):
            box = item.bbox
            records.append(
                {
                    "frame_id": item.frame_id,
                    "label": item.label,
                    "confidence": item.confidence,
                    "bbox": [box.xmin, box.ymin, box.xmax, box.ymax],
                }
            )
    _write(records, args.output)


#: Kept here so that building the parser does not import the last-mile package.
_LASTMILE_SCENARIOS = (
    "base", "u_turn_blocked", "conflicting_address", "expired_gate_report",
    "u_turn_blocked_expired_report", "lift_outage", "tower_c",
)


def _lastmile_demo_command(args: argparse.Namespace) -> None:
    from .lastmile.demo import format_demo, run_demo

    report = run_demo(args.scenario)
    if args.json or args.output:
        _write(report, args.output)
    else:
        print(format_demo(report))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opentrace-ml", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    split = commands.add_parser("rdd2022-split", help="Deterministic train/validation split")
    split.add_argument("--root", type=Path, required=True, help="Extracted RDD2022 train folder")
    split.add_argument("--validation-fraction", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--output", type=Path)
    split.set_defaults(handler=_split_command)

    predict = commands.add_parser("predict-detections", help="Run an RTMDet checkpoint")
    predict.add_argument("--config", type=Path, required=True, help="Trusted MMDetection config")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--images", type=Path, required=True)
    predict.add_argument("--class-names", default="D00,D10,D20,D40",
                         help="Comma-separated labels in checkpoint order")
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--confidence", type=float, default=0.001,
                         help="Keep low-confidence boxes so AP sees the full curve")
    predict.add_argument("--output", type=Path)
    predict.set_defaults(handler=_predict_command)

    evaluate = commands.add_parser("evaluate-detections", help="Score predictions")
    evaluate.add_argument("--annotations", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--split", type=Path, help="JSON from rdd2022-split")
    evaluate.add_argument("--subset", choices=("train", "validation"), default="validation")
    evaluate.add_argument("--iou", type=float, default=0.5)
    evaluate.add_argument("--confidence", type=float, default=0.5,
                          help="Operating point for precision/recall/F1 (AP uses all scores)")
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(handler=_evaluate_command)

    demo = commands.add_parser("lastmile-demo", help="Offline demo on a fictional neighbourhood")
    demo.add_argument("--scenario", choices=_LASTMILE_SCENARIOS, default="base")
    demo.add_argument("--json", action="store_true", help="Print the full machine-readable report")
    demo.add_argument("--output", type=Path, help="Write the JSON report to a file")
    demo.set_defaults(handler=_lastmile_demo_command)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, TypeError, OSError) as error:
        print(f"opentrace-ml: error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":  # pragma: no cover
    main()
