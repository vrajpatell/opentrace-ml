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
    """Normalize the image suffix and separators without losing dataset identity.

    RDD2022 stores corresponding files under images/ and annotations/xmls/.
    Preserve their common parent, including any country, trip or split directory.
    """
    path = PurePosixPath(frame_id.replace("\\", "/"))
    parent = path.parent
    if parent.name.lower() in {"images", "jpegimages"}:
        parent = parent.parent
    name = path.stem if path.suffix.lower() in IMAGE_SUFFIXES else path.name
    return (parent / name).as_posix()


def _keyed(item: Detection) -> Detection:
    if item.frame_id is None:
        return item
    return replace(item, frame_id=frame_key(item.frame_id))


def _annotation_key(path: Path, root: Path | None, frame_id: str) -> str:
    key = frame_key(frame_id)
    if root is None or "/" in key:
        return key
    parent = path.relative_to(root).parent
    if parent.name.lower() == "xmls" and parent.parent.name.lower() == "annotations":
        parent = parent.parent
    if parent.name.lower() == "annotations":
        parent = parent.parent
    return (PurePosixPath(parent.as_posix()) / key).as_posix()


def load_ground_truth(
    paths: Sequence[Path], *, root: Path | None = None
) -> tuple[list[Detection], frozenset[str]]:
    """Read all selected image keys, including images with no boxes.

    Pass the dataset root to distinguish identical names in separate directories.
    """
    detections: list[Detection] = []
    frames: set[str] = set()
    for path in paths:
        frame_id, boxes = read_pascal_voc(path)
        key = _annotation_key(path, root, frame_id)
        if key in frames:
            raise ValueError(f"Duplicate annotation frame ID: {key!r}")
        frames.add(key)
        detections.extend(replace(item, frame_id=key) for item in boxes)
    return detections, frozenset(frames)


def _bare_name(item: Detection) -> bool:
    return item.frame_id is not None and "/" not in item.frame_id and "\\" not in item.frame_id


def _resolve_legacy_names(
    predictions: Sequence[Detection], frames: Collection[str]
) -> list[Detection]:
    """Accept a bare filename only when unique across the entire dataset."""
    by_name: dict[str, set[str]] = {}
    for key in frames:
        by_name.setdefault(PurePosixPath(key).name, set()).add(key)
    resolved = []
    for item in predictions:
        if _bare_name(item) and item.frame_id is not None:
            key = frame_key(item.frame_id)
            if key in by_name:
                matches = by_name[key]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous frame {key!r}, use dataset-relative paths")
                item = replace(item, frame_id=next(iter(matches)))
        resolved.append(item)
    return resolved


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
    ground_truth, frames = load_ground_truth(paths, root=args.annotations)
    predictions = load_predictions(args.predictions)
    if any(_bare_name(item) for item in predictions):
        # A basename unique within validation may still have a training twin.
        all_frames = set(frames)
        if args.split:
            selected = set(paths)
            for path in args.annotations.rglob("*.xml"):
                if path not in selected:
                    frame_id, _ = read_pascal_voc(path)
                    key = _annotation_key(path, args.annotations, frame_id)
                    if key in all_frames:
                        raise ValueError(f"Duplicate annotation frame ID: {key!r}")
                    all_frames.add(key)
        predictions = _resolve_legacy_names(predictions, all_frames)
    _write(
        evaluation_report(
            ground_truth,
            predictions,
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
    seen: set[str] = set()
    for image in images:
        frame_id = image.relative_to(args.images).as_posix()
        key = frame_key(frame_id)
        if key in seen:
            raise ValueError(f"Duplicate image frame ID: {key!r}")
        seen.add(key)
        for item in detector.predict(image, frame_id=frame_id):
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
