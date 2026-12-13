"""Model-agnostic readers for public road-damage detection annotations."""

from __future__ import annotations

from pathlib import Path
from xml.etree.ElementTree import ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import ParseError as DefusedParseError
from defusedxml.ElementTree import parse as safe_parse

from .models import BoundingBox, Detection


def parse_pascal_voc(
    annotation_path: str | Path,
    *,
    timestamp_seconds: float = 0.0,
    confidence: float = 1.0,
) -> list[Detection]:
    """Parse one Pascal VOC XML file, as used by RDD2022.

    Ground-truth annotations do not contain confidence or video timestamps, so
    callers provide them explicitly when joining annotations to a trip.
    """

    path = Path(annotation_path)
    try:
        root = safe_parse(path).getroot()
    except DefusedXmlException as error:
        raise ValueError(f"{path.name} uses forbidden XML entities or DTD features") from error
    # On Python 3.10 defusedxml raises its own ParseError copy, not the stdlib class.
    except (ParseError, DefusedParseError) as error:
        raise ValueError(f"{path.name} is not valid XML") from error
    detections: list[Detection] = []

    for item in root.findall("object"):
        name = item.findtext("name")
        box = item.find("bndbox")
        if not name or box is None:
            continue

        coordinates = ("xmin", "ymin", "xmax", "ymax")
        values = {coordinate: box.findtext(coordinate) for coordinate in coordinates}
        if any(value is None for value in values.values()):
            continue

        detections.append(
            Detection(
                label=name,
                confidence=confidence,
                bbox=BoundingBox(**{key: float(value) for key, value in values.items()}),
                timestamp_seconds=timestamp_seconds,
                frame_id=root.findtext("filename") or path.stem,
            )
        )

    return detections
