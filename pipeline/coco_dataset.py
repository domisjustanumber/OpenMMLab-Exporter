"""The COCO ``val2017`` split: find it, check it, and select the images of a pass.

This module uses ASD-STE100 Simplified Technical English.

The pipeline needs three things from the dataset: the image files, the instances JSON and the
``file_name -> image_id`` map of the annotations. The standard ``json`` module reads the
annotations. Only skellybench imports ``faster_coco_eval``.

Root lookup (D16): the ``--coco-root`` option, then ``OPENMMLAB_EXPORTER_DATA_ROOT``, then
``../_datasets/coco_data/coco_val2017`` beside the checkout. The root has this layout, which the
container mount also uses::

    <root>/coco/annotations/instances_val2017.json
    <root>/coco/images/val2017/*.jpg

Image selection:

- An accuracy pass uses all images in file-name order. ``--limit N`` selects a stride subset of N
  images. The list then stops at the last complete batch, so every batch is full.
- A performance pass uses a stride subset of ``--benchmark-images`` images.
- Every pass of one size and batch uses the same images, in the same order and the same batches.

The ``dataset`` blocks of this module hold only the image selection: the hashes, the counts, the
selection and the limit. The adapter supplies the name, the split, the annotation file and the
categories (``adapter.dataset``). ``pipeline.accuracy.dataset_block`` joins the two parts.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from report_core import sha256_file

ENV_VAR = "OPENMMLAB_EXPORTER_DATA_ROOT"

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "_datasets" / "coco_data" / "coco_val2017"
"""``pipeline/coco_dataset.py`` -> checkout root -> the shared dataset beside the checkout."""

ANNOTATION_RELATIVE = Path("coco") / "annotations" / "instances_val2017.json"
IMAGES_RELATIVE = Path("coco") / "images" / "val2017"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg"})
EXPECTED_IMAGE_COUNT = 5000


class CocoDatasetError(RuntimeError):
    """The COCO validation split is missing or not complete."""


@dataclass(frozen=True)
class CocoValDataset:
    """The checked COCO val2017 split. The paths are local and never go into a report."""

    root: Path
    images_dir: Path
    annotation_file: Path
    image_count: int


def resolve_dataset_root(cli_root: str | Path | None = None, *, environ: Mapping[str, str] | None = None) -> Path:
    """Return the dataset root in the D16 order, as an absolute path."""
    if cli_root is not None:
        return Path(cli_root).expanduser().resolve()
    value = (environ if environ is not None else os.environ).get(ENV_VAR)
    if value:
        return Path(value).expanduser().resolve()
    return DEFAULT_DATA_ROOT.resolve()


def list_image_paths(dataset: CocoValDataset) -> list[Path]:
    """Return the JPEG files of the split, sorted by name."""
    return sorted(
        path for path in dataset.images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def ensure_validation_dataset(
    root: str | Path | None = None,
    *,
    require_full_split: bool = True,
    environ: Mapping[str, str] | None = None,
) -> CocoValDataset:
    """Check the split below *root* and return it.

    Raises:
        CocoDatasetError: with every missing part, so that the user can correct the setup.
    """
    resolved = resolve_dataset_root(root, environ=environ)
    images_dir = resolved / IMAGES_RELATIVE
    annotation_file = resolved / ANNOTATION_RELATIVE
    problems: list[str] = []
    if not resolved.is_dir():
        problems.append(f"the dataset root does not exist: {resolved}")
    if not images_dir.is_dir():
        problems.append(f"the images folder is missing: {images_dir}")
    if not annotation_file.is_file():
        problems.append(f"the annotation file is missing: {annotation_file}")
    if problems:
        raise CocoDatasetError(
            "COCO val2017 is not available:\n  - "
            + "\n  - ".join(problems)
            + f"\nSet --coco-root or {ENV_VAR} to a complete split."
        )
    dataset = CocoValDataset(resolved, images_dir, annotation_file, 0)
    count = len(list_image_paths(dataset))
    if count == 0:
        raise CocoDatasetError(f"no JPEG images in {images_dir}")
    if require_full_split and count != EXPECTED_IMAGE_COUNT:
        raise CocoDatasetError(f"{images_dir} has {count} images, expected {EXPECTED_IMAGE_COUNT}")
    return CocoValDataset(resolved, images_dir, annotation_file, count)


def build_ground_truth(annotation_file: str | Path) -> dict[str, int]:
    """Read the instances JSON and return the ``file_name -> image_id`` map.

    The file name is not the image id. The map in the annotations is the authority.
    """
    try:
        with open(annotation_file, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise CocoDatasetError(f"cannot read {annotation_file}: {exc}") from exc
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images:
        raise CocoDatasetError(f"{annotation_file} has no images")
    return {Path(image["file_name"]).name: int(image["id"]) for image in images}


def annotation_sha256(annotation_file: str | Path) -> str:
    """Return the SHA-256 of the annotation file."""
    return sha256_file(annotation_file)


def image_list_sha256(paths: Sequence[Path]) -> str:
    """Return the SHA-256 of the image file names, one per line, in pass order."""
    return hashlib.sha256("\n".join(path.name for path in paths).encode("utf-8")).hexdigest()


def stride_subset(paths: Sequence[Path], count: int) -> list[Path]:
    """Return *count* images spread evenly over the sorted list. The selection is deterministic."""
    ordered = list(paths)
    if count < 1:
        raise ValueError("the image count must be >= 1")
    if count >= len(ordered):
        return ordered
    step = len(ordered) / float(count)
    return [ordered[int(index * step)] for index in range(count)]


def complete_batches(paths: Sequence[Path], batch_size: int) -> list[Path]:
    """Return *paths* without the images of the last, incomplete batch."""
    usable = (len(paths) // batch_size) * batch_size
    if usable == 0:
        raise ValueError(f"need at least {batch_size} images for one complete batch, found {len(paths)}")
    return list(paths[:usable])


@dataclass(frozen=True)
class AccuracyImages:
    """The images of one accuracy group (size and batch), their COCO ids and the ``dataset`` block."""

    paths: tuple[Path, ...]
    image_ids: tuple[int, ...]
    dataset: dict[str, Any]

    @property
    def full(self) -> bool:
        """True when the pass uses the full split (no ``--limit``)."""
        return self.dataset.get("limit") is None


def accuracy_images(
    all_paths: Sequence[Path],
    ground_truth: Mapping[str, int],
    *,
    batch_size: int,
    limit: int | None,
    annotation_sha: str,
) -> AccuracyImages:
    """Return the images of the accuracy passes of one batch size, and their image selection block."""
    selected = stride_subset(all_paths, limit) if limit is not None else list(all_paths)
    paths = complete_batches(selected, batch_size)
    missing = [path.name for path in paths if path.name not in ground_truth]
    if missing:
        raise CocoDatasetError(f"{len(missing)} image(s) are not in the annotations, for example {missing[0]}")
    if limit is not None:
        selection = f"stride sample of {len(selected)} (--limit {limit})"
    elif len(paths) == len(all_paths):
        selection = "all"
    else:
        selection = f"all, without the last incomplete batch ({len(paths)} of {len(all_paths)})"
    return AccuracyImages(
        paths=tuple(paths),
        image_ids=tuple(int(ground_truth[path.name]) for path in paths),
        dataset={
            "annotation_sha256": annotation_sha,
            "image_list_sha256": image_list_sha256(paths),
            "images_available": len(all_paths),
            "images_used": len(paths),
            "selection": selection,
            "limit": limit,
        },
    )


def performance_images(all_paths: Sequence[Path], *, count: int, batch_size: int) -> tuple[list[Path], dict[str, Any]]:
    """Return the images of a performance pass and its image selection block. It reads no annotations."""
    selected = stride_subset(all_paths, count)
    paths = complete_batches(selected, batch_size)
    return paths, {
        "annotation_sha256": None,
        "image_list_sha256": image_list_sha256(paths),
        "images_available": len(all_paths),
        "images_used": len(paths),
        "selection": f"stride sample of {len(selected)}",
        "limit": None,
    }


__all__ = [
    "ANNOTATION_RELATIVE",
    "AccuracyImages",
    "CocoDatasetError",
    "CocoValDataset",
    "DEFAULT_DATA_ROOT",
    "ENV_VAR",
    "EXPECTED_IMAGE_COUNT",
    "IMAGES_RELATIVE",
    "accuracy_images",
    "annotation_sha256",
    "build_ground_truth",
    "complete_batches",
    "ensure_validation_dataset",
    "image_list_sha256",
    "list_image_paths",
    "performance_images",
    "resolve_dataset_root",
    "stride_subset",
]
