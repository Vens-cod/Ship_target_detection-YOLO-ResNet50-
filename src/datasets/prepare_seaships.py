#!/usr/bin/env python3
"""Prepare the SeaShips(7000) archive for this graduation project.

This program deliberately separates immutable source data from generated data:

    data/raw/SeaShips/              original VOC archive contents
    data/metadata/                  manifests, checks and source-group mapping
    data/detection/                 generated one-class YOLO detector dataset

The production pipeline is a cascade: YOLO detects ``ship`` and ResNet50 later
classifies the crop into one of SeaShips' six fine-grained classes.  Therefore
the YOLO label written here is always class 0 (ship); the original fine class is
preserved in ``data/metadata/seaships_instances.csv`` for the classification
stage.

Important: the released archive does not contain a video-source identifier.
The task brief says frames from one video source must not cross train/val/test.
For that reason this script refuses to create a final train/val/test dataset
until ``data/metadata/source_groups.csv`` has a non-empty ``video_source`` for
every image.  Do not bypass this check by treating every image as a source.

Examples (run from the project root):

    conda run -n ship python src/datasets/prepare_seaships.py
    # Build a development-only image-level split to start baseline training:
    conda run -n ship python src/datasets/prepare_seaships.py --build-dev
    # Fill data/metadata/source_groups.csv with verified source IDs, then build
    # the final source-aware split:
    conda run -n ship python src/datasets/prepare_seaships.py --build

Only use --force when you intentionally want to replace generated outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable
import xml.etree.ElementTree as ET

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = PROJECT_ROOT.parent / "SeaShips(7000).zip"
RAW_DIR_NAME = "SeaShips"
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
FINE_CLASSES = (
    "ore carrier",
    "bulk cargo carrier",
    "general cargo ship",
    "container ship",
    "fishing boat",
    "passenger ship",
)


@dataclass(frozen=True)
class Annotation:
    """A validated VOC annotation and its fine-grained ship instances."""

    image_id: str
    image_path: Path
    width: int
    height: int
    objects: tuple[tuple[str, int, int, int, int], ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract, inspect and convert SeaShips VOC data for the project."
    )
    parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT,
        help="Project root (default: inferred from this script).",
    )
    parser.add_argument(
        "--archive", type=Path, default=None,
        help="Path to SeaShips(7000).zip (default: one directory above project root).",
    )
    build_mode = parser.add_mutually_exclusive_group()
    build_mode.add_argument(
        "--build", action="store_true",
        help="Build final data/detection after source_groups.csv has been verified.",
    )
    build_mode.add_argument(
        "--build-dev", action="store_true",
        help=("Build data/detection_dev using a deterministic image-level stratified "
              "split. This is for development/baselines only, not final thesis metrics."),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Replace the generated detection dataset and generated metadata files.",
    )
    parser.add_argument("--seed", type=int, default=20261121, help="Split seed.")
    return parser.parse_args()


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def require_project_layout(project_root: Path) -> None:
    for relative in ("data/raw", "data/detection", "configs", "src/datasets"):
        path = project_root / relative
        path.mkdir(parents=True, exist_ok=True)


def is_raw_dataset_complete(raw_dir: Path) -> bool:
    return (
        (raw_dir / "JPEGImages").is_dir()
        and (raw_dir / "Annotations").is_dir()
        and len(list((raw_dir / "JPEGImages").glob("*.jpg"))) == 7000
        and len(list((raw_dir / "Annotations").glob("*.xml"))) == 7000
    )


def safe_extract_archive(archive: Path, raw_dir: Path) -> None:
    """Extract only expected archive members and reject Zip Slip paths."""
    if not archive.is_file():
        die(f"Archive not found: {archive}")
    if is_raw_dataset_complete(raw_dir):
        print(f"[1/4] Raw archive already extracted: {raw_dir}")
        return

    if raw_dir.exists() and any(raw_dir.iterdir()):
        die(
            f"Raw directory is incomplete and not empty: {raw_dir}. "
            "Inspect it manually, then remove only its partial contents before rerunning."
        )

    allowed_prefixes = ("JPEGImages/", "Annotations/", "ImageSets/")
    print(f"[1/4] Extracting original archive to: {raw_dir}")
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        selected = []
        for member in members:
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                die(f"Unsafe member in archive: {member.filename}")
            normalized = name.as_posix()
            if normalized.startswith(allowed_prefixes):
                selected.append(member)

        if not selected:
            die("No expected SeaShips files found in archive.")
        raw_dir.mkdir(parents=True, exist_ok=True)
        for index, member in enumerate(selected, start=1):
            source.extract(member, raw_dir)
            if index % 1000 == 0 or index == len(selected):
                print(f"    extracted {index}/{len(selected)} files")

    if not is_raw_dataset_complete(raw_dir):
        die("Extraction finished but did not produce 7000 JPGs and 7000 XMLs.")


def child_text(parent: ET.Element, name: str) -> str:
    element = parent.find(name)
    return (element.text or "").strip() if element is not None else ""


def parse_annotation(xml_path: Path, image_dir: Path) -> tuple[Annotation | None, list[str]]:
    issues: list[str] = []
    image_id = xml_path.stem
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        return None, [f"{image_id}: XML parse error: {exc}"]

    filename = child_text(root, "filename") or f"{image_id}.jpg"
    image_path = image_dir / filename
    size = root.find("size")
    if size is None:
        return None, [f"{image_id}: missing <size>"]
    try:
        width = int(child_text(size, "width"))
        height = int(child_text(size, "height"))
    except ValueError:
        return None, [f"{image_id}: invalid image dimensions"]
    if width <= 0 or height <= 0:
        return None, [f"{image_id}: non-positive image dimensions"]
    if not image_path.is_file():
        return None, [f"{image_id}: image missing: {filename}"]

    objects: list[tuple[str, int, int, int, int]] = []
    for object_node in root.findall("object"):
        fine_class = child_text(object_node, "name").lower()
        if fine_class not in FINE_CLASSES:
            issues.append(f"{image_id}: unknown class: {fine_class!r}")
            continue
        box = object_node.find("bndbox")
        if box is None:
            issues.append(f"{image_id}: {fine_class} missing <bndbox>")
            continue
        try:
            xmin = int(float(child_text(box, "xmin")))
            ymin = int(float(child_text(box, "ymin")))
            xmax = int(float(child_text(box, "xmax")))
            ymax = int(float(child_text(box, "ymax")))
        except ValueError:
            issues.append(f"{image_id}: {fine_class} has non-numeric box")
            continue

        # VOC boxes are inclusive. Clamp malformed boundary values before
        # conversion while recording only irrecoverable (zero-area) boxes.
        xmin, xmax = max(0, xmin), min(width, xmax)
        ymin, ymax = max(0, ymin), min(height, ymax)
        if xmax <= xmin or ymax <= ymin:
            issues.append(f"{image_id}: {fine_class} has invalid box")
            continue
        objects.append((fine_class, xmin, ymin, xmax, ymax))

    if not objects:
        issues.append(f"{image_id}: no valid objects")
        return None, issues
    return Annotation(image_id, image_path, width, height, tuple(objects)), issues


def inspect_annotations(raw_dir: Path) -> tuple[list[Annotation], list[str]]:
    print("[2/4] Validating VOC annotations and building metadata")
    image_dir = raw_dir / "JPEGImages"
    annotations: list[Annotation] = []
    issues: list[str] = []
    xml_paths = sorted((raw_dir / "Annotations").glob("*.xml"))
    for index, xml_path in enumerate(xml_paths, start=1):
        annotation, annotation_issues = parse_annotation(xml_path, image_dir)
        issues.extend(annotation_issues)
        if annotation is not None:
            annotations.append(annotation)
        if index % 1000 == 0 or index == len(xml_paths):
            print(f"    checked {index}/{len(xml_paths)} XML files")
    return annotations, issues


def write_metadata(metadata_dir: Path, annotations: Iterable[Annotation], issues: list[str]) -> None:
    metadata_dir.mkdir(parents=True, exist_ok=True)
    annotations = list(annotations)
    instance_path = metadata_dir / "seaships_instances.csv"
    with instance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "image_file", "width", "height", "fine_class", "xmin", "ymin", "xmax", "ymax"])
        for item in annotations:
            for fine_class, xmin, ymin, xmax, ymax in item.objects:
                writer.writerow([item.image_id, item.image_path.name, item.width, item.height, fine_class, xmin, ymin, xmax, ymax])

    image_path = metadata_dir / "seaships_images.csv"
    with image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "image_file", "width", "height", "object_count", "fine_classes"])
        for item in annotations:
            writer.writerow([
                item.image_id, item.image_path.name, item.width, item.height,
                len(item.objects), ";".join(sorted({box[0] for box in item.objects})),
            ])

    (metadata_dir / "annotation_issues.txt").write_text(
        "\n".join(issues) + ("\n" if issues else ""), encoding="utf-8"
    )

    class_counts = Counter(box[0] for item in annotations for box in item.objects)
    report = {
        "dataset": "SeaShips(7000)",
        "valid_images": len(annotations),
        "valid_instances": sum(len(item.objects) for item in annotations),
        "class_instance_counts": dict(sorted(class_counts.items())),
        "issue_count": len(issues),
        "fine_classes": list(FINE_CLASSES),
    }
    (metadata_dir / "annotation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def ensure_source_group_template(metadata_dir: Path, annotations: Iterable[Annotation]) -> Path:
    """Create, but never overwrite, the human-verification source mapping."""
    mapping_path = metadata_dir / "source_groups.csv"
    if mapping_path.exists():
        return mapping_path
    with mapping_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "video_source", "evidence_or_note"])
        for item in annotations:
            writer.writerow([item.image_id, "", "Fill with a verified source/video ID before final split"])
    return mapping_path


def load_source_groups(mapping_path: Path, image_ids: set[str]) -> dict[str, str]:
    groups: dict[str, str] = {}
    with mapping_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        expected = {"image_id", "video_source"}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            die(f"{mapping_path} must contain columns: image_id, video_source")
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            source = (row.get("video_source") or "").strip()
            if image_id in image_ids:
                if not source:
                    die(
                        f"{mapping_path} has no verified video_source for image {image_id}. "
                        "Final splitting is intentionally blocked."
                    )
                if image_id in groups:
                    die(f"Duplicate image_id in {mapping_path}: {image_id}")
                groups[image_id] = source
    missing = sorted(image_ids - groups.keys())
    if missing:
        die(f"{mapping_path} is missing {len(missing)} image IDs (first: {missing[0]}).")
    return groups


def group_annotations(annotations: Iterable[Annotation], source_groups: dict[str, str]) -> dict[str, list[Annotation]]:
    grouped: dict[str, list[Annotation]] = defaultdict(list)
    for item in annotations:
        grouped[source_groups[item.image_id]].append(item)
    return dict(grouped)


def vector_for(items: Iterable[Annotation]) -> Counter[str]:
    return Counter(box[0] for item in items for box in item.objects)


def assign_groups(grouped: dict[str, list[Annotation]], seed: int) -> dict[str, list[Annotation]]:
    """Greedily balance source groups by image count and fine-class instances."""
    rng = random.Random(seed)
    total_images = sum(len(items) for items in grouped.values())
    total_vector = vector_for(item for items in grouped.values() for item in items)
    targets = {
        split: {
            "images": total_images * ratio,
            "classes": {name: total_vector[name] * ratio for name in FINE_CLASSES},
        }
        for split, ratio in SPLIT_RATIOS.items()
    }
    assigned: dict[str, list[Annotation]] = {split: [] for split in SPLITS}
    current_images = Counter()
    current_classes: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}

    # Larger groups must be placed first. The seeded hash only breaks exact ties,
    # making the result reproducible while avoiding fixed lexical bias.
    ordered = sorted(
        grouped.items(),
        key=lambda pair: (-len(pair[1]), -sum(len(item.objects) for item in pair[1]), rng.random()),
    )
    for _, items in ordered:
        group_vector = vector_for(items)

        def cost(split: str) -> float:
            image_cost = ((current_images[split] + len(items) - targets[split]["images"]) / max(targets[split]["images"], 1)) ** 2
            class_cost = sum(
                ((current_classes[split][name] + group_vector[name] - targets[split]["classes"][name]) / max(targets[split]["classes"][name], 1)) ** 2
                for name in FINE_CLASSES
            )
            return image_cost + 0.25 * class_cost

        chosen = min(SPLITS, key=cost)
        assigned[chosen].extend(items)
        current_images[chosen] += len(items)
        current_classes[chosen].update(group_vector)

    return assigned


def primary_fine_class(item: Annotation) -> str:
    """Return a stable per-image stratum label for development-only splitting."""
    counts = Counter(box[0] for box in item.objects)
    # Multi-ship images can contain several types.  The most frequent type gives
    # a stable, sufficiently populated label for a basic stratified development
    # split; all original types remain in the manifest.
    return min(counts, key=lambda name: (-counts[name], name))


def assign_development_split(annotations: list[Annotation], seed: int) -> dict[str, list[Annotation]]:
    """Make an exact 4900/1400/700 image-level stratified development split."""
    labels = [primary_fine_class(item) for item in annotations]
    train_items, remaining_items, _, remaining_labels = train_test_split(
        annotations,
        labels,
        train_size=SPLIT_RATIOS["train"],
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    val_items, test_items = train_test_split(
        remaining_items,
        train_size=SPLIT_RATIOS["val"] / (SPLIT_RATIOS["val"] + SPLIT_RATIOS["test"]),
        random_state=seed,
        shuffle=True,
        stratify=remaining_labels,
    )
    assignments = {"train": train_items, "val": val_items, "test": test_items}
    expected = {"train": 4900, "val": 1400, "test": 700}
    actual = {split: len(items) for split, items in assignments.items()}
    if actual != expected:
        die(f"Development split is not 7:2:1: expected {expected}, got {actual}")
    return assignments


def yolo_lines(item: Annotation) -> str:
    lines = []
    for _, xmin, ymin, xmax, ymax in item.objects:
        x_center = ((xmin + xmax) / 2) / item.width
        y_center = ((ymin + ymax) / 2) / item.height
        box_width = (xmax - xmin) / item.width
        box_height = (ymax - ymin) / item.height
        lines.append(f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
    return "\n".join(lines) + "\n"


def clear_generated_dataset(detection_dir: Path) -> None:
    for child in (detection_dir / "images", detection_dir / "labels"):
        if child.exists():
            shutil.rmtree(child)
    for child in (detection_dir / "split_manifest.csv", detection_dir / "dataset_report.json"):
        child.unlink(missing_ok=True)


def build_yolo_dataset(
    project_root: Path,
    output_dir_name: str,
    config_file_name: str,
    assignments: dict[str, list[Annotation]],
    source_groups: dict[str, str],
    force: bool,
    seed: int,
    split_mode: str,
    source_grouping_verified: bool,
) -> None:
    detection_dir = project_root / "data" / output_dir_name
    output_exists = any((detection_dir / part).exists() and any((detection_dir / part).rglob("*")) for part in ("images", "labels"))
    if output_exists and not force:
        die(f"Generated data already exists in {detection_dir}. Re-run with --force to replace it.")
    if output_exists:
        clear_generated_dataset(detection_dir)

    print(f"[4/4] Writing one-class YOLO dataset: data/{output_dir_name}")
    manifest_rows: list[list[str]] = []
    for split in SPLITS:
        image_out = detection_dir / "images" / split
        label_out = detection_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(assignments[split], start=1):
            shutil.copy2(item.image_path, image_out / item.image_path.name)
            (label_out / f"{item.image_id}.txt").write_text(yolo_lines(item), encoding="utf-8")
            manifest_rows.append([
                item.image_id, split, source_groups[item.image_id], item.image_path.name,
                str(len(item.objects)), ";".join(sorted({box[0] for box in item.objects})),
            ])
            if index % 1000 == 0 or index == len(assignments[split]):
                print(f"    {split}: wrote {index}/{len(assignments[split])} images")

    with (detection_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "split", "video_source", "image_file", "object_count", "fine_classes"])
        writer.writerows(manifest_rows)

    report = {
        "task": "YOLO one-class vessel detection for YOLO + ResNet50 cascade",
        "detector_classes": ["ship"],
        "fine_classes_preserved_in": "data/metadata/seaships_instances.csv",
        "split_seed": seed,
        "split_mode": split_mode,
        "source_grouping_verified": source_grouping_verified,
        "split_ratios_requested": SPLIT_RATIOS,
        "split_image_counts": {split: len(assignments[split]) for split in SPLITS},
        "split_instance_counts": {split: sum(len(item.objects) for item in assignments[split]) for split in SPLITS},
        "split_source_counts": {split: len({source_groups[item.image_id] for item in assignments[split]}) for split in SPLITS},
        "split_fine_class_counts": {
            split: dict(sorted(vector_for(assignments[split]).items())) for split in SPLITS
        },
        "source_leakage_check": (
            len({
                source for split in SPLITS
                for source in {source_groups[item.image_id] for item in assignments[split]}
            }) == sum(
                len({source_groups[item.image_id] for item in assignments[split]})
                for split in SPLITS
            )
            if source_grouping_verified else None
        ),
        "warning": (
            None if source_grouping_verified else
            "Development split only: source metadata is unavailable, so video-source leakage cannot be verified."
        ),
    }
    (detection_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    data_yaml = (
        "# Generated by src/datasets/prepare_seaships.py\n"
        "# YOLO detects vessels; ResNet50 performs fine-grained type classification.\n"
        f"# Split mode: {split_mode}.\n"
        f"path: ../data/{output_dir_name}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n  0: ship\n"
    )
    (project_root / "configs" / config_file_name).write_text(data_yaml, encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    archive = (args.archive or (project_root.parent / "SeaShips(7000).zip")).resolve()
    require_project_layout(project_root)
    raw_dir = project_root / "data" / "raw" / RAW_DIR_NAME
    metadata_dir = project_root / "data" / "metadata"

    safe_extract_archive(archive, raw_dir)
    annotations, issues = inspect_annotations(raw_dir)
    if len(annotations) < 3000:
        die(f"Only {len(annotations)} valid images found; task requires at least 3000.")
    write_metadata(metadata_dir, annotations, issues)
    group_file = ensure_source_group_template(metadata_dir, annotations)

    summary = Counter(box[0] for item in annotations for box in item.objects)
    print(f"[3/4] Metadata written: {metadata_dir}")
    print(f"      valid images={len(annotations)}, valid boxes={sum(summary.values())}, issues={len(issues)}")
    print("      per-class boxes=" + ", ".join(f"{name}: {summary[name]}" for name in FINE_CLASSES))

    if not args.build and not args.build_dev:
        print("\nRaw extraction and annotation validation are complete.")
        print(f"Before final 7:2:1 split, fill verified video-source IDs in:\n  {group_file}")
        print("Then run this command again with --build.")
        return

    if args.build_dev:
        # Image-level grouping is intentionally isolated in data/detection_dev.
        # It lets us develop and debug the complete training pipeline now, but it
        # must never be presented as a verified source-wise experimental split.
        source_groups = {item.image_id: item.image_id for item in annotations}
        assignments = assign_development_split(annotations, args.seed)
        build_yolo_dataset(
            project_root, "detection_dev", "data_dev.yaml", assignments, source_groups,
            args.force, args.seed, "image_level_stratified_development_only", False,
        )
        print("\nDone. data/detection_dev and configs/data_dev.yaml are ready for development baseline training.")
        print("Do not use this split as final thesis evidence until video-source grouping is verified.")
        return

    source_groups = load_source_groups(group_file, {item.image_id for item in annotations})
    assignments = assign_groups(group_annotations(annotations, source_groups), args.seed)
    build_yolo_dataset(
        project_root, "detection", "data.yaml", assignments, source_groups,
        args.force, args.seed, "verified_video_source_grouped", True,
    )
    print("\nDone. data/detection and configs/data.yaml are ready for final YOLO baseline training.")


if __name__ == "__main__":
    main()
