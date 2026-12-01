"""Identify OCR inputs and score localized text regions in OmniDocBench pages."""

import hashlib
import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, zip_longest

from common import edit_distance

REGION_MIN_IOU = 0.5
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Page:
    page_id: str
    path: str
    sha256: str
    language: str = "unknown"
    source: str = "unknown"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pages(directory, snapshot, limit, page_list=None):
    references = {}
    metadata = {}
    if snapshot:
        annotation = snapshot / "OmniDocBench.json"
        groups = defaultdict(list)
        for item in json.loads(annotation.read_text()):
            info = item["page_info"]
            name = info["image_path"]
            image = snapshot / "images" / name
            if not image.is_file():
                continue
            attr = info["page_attribute"]
            groups[attr["data_source"]].append(
                (name, image, attr["language"], attr["data_source"])
            )
            references[name] = item
        for group in groups.values():
            group.sort()
        candidates = [
            entry
            for batch in zip_longest(*(groups[k] for k in sorted(groups)))
            for entry in batch
            if entry
        ]
        metadata = {
            "dataset": "OmniDocBench",
            "snapshot": snapshot.name,
            "annotation_sha256": file_hash(annotation),
            "available_pages": len(candidates),
        }
    else:
        candidates = [
            (p.name, p, "unknown", "unknown")
            for p in sorted(directory.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXT
        ]
    if page_list:
        ids = [line for line in page_list.read_text().splitlines() if line]
        available = {row[0]: row for row in candidates}
        if len(ids) != len(set(ids)) or any(name not in available for name in ids):
            raise ValueError("page list contains a duplicate or unavailable image")
        candidates = [available[name] for name in ids]
    pages = [
        Page(name, str(path), file_hash(path), lang, source)
        for name, path, lang, source in candidates[:limit]
    ]
    if not pages or len({p.page_id for p in pages}) != len(pages):
        raise ValueError("empty workload or duplicate page ID")
    return pages, references, metadata


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def overlap(a, b):
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    intersection = area(
        (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    )
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0


def text_score(reference, prediction):
    """Greedy one-to-one IoU matching for annotated text paragraphs only."""
    regions = []
    for block in reference["layout_dets"]:
        if (
            block["category_type"] != "text_block"
            or block.get("ignore")
            or not normalized(block.get("text") or "")
        ):
            continue
        poly = block["poly"]
        regions.append(
            (
                (min(poly[::2]), min(poly[1::2]), max(poly[::2]), max(poly[1::2])),
                normalized(block["text"]),
            )
        )
    blocks = prediction["blocks"]
    pairs = sorted(
        (
            (overlap(box, b["bbox_xyxy"]), i, j)
            for i, (box, _) in enumerate(regions)
            for j, b in enumerate(blocks)
        ),
        reverse=True,
    )
    overlapping = {i for iou, i, _ in pairs if iou > 0}
    eligible = {i for iou, i, _ in pairs if iou >= REGION_MIN_IOU}
    matched, used = {}, set()
    for iou, i, j in pairs:
        if iou < REGION_MIN_IOU:
            break
        if i not in matched and j not in used:
            matched[i] = normalized(blocks[j].get("text") or "")
            used.add(j)
    missed_chars = sum(
        len(ref) for i, (_, ref) in enumerate(regions) if i not in matched
    )
    raw_edits = space_edits = missed_chars
    for i, text in matched.items():
        ref = regions[i][1]
        edits = edit_distance(ref, text)
        raw_edits += edits
        space_edits += (
            edit_distance(ref, normalized(text.replace("▁", " ")))
            if "▁" in text
            else edits
        )
    return {
        "reference_regions": len(regions),
        "matched_regions": len(matched),
        "no_overlap_regions": len(regions) - len(overlapping),
        "below_threshold_regions": len(overlapping - eligible),
        "contested_regions": len(eligible) - len(matched),
        "reference_chars": sum(len(text) for _, text in regions),
        "unmatched_reference_chars": missed_chars,
        "character_edits": raw_edits,
        "boundary_space_character_edits": space_edits,
    }


def markdown_artifacts(text):
    """Expose long repeated punctuation and visible tokenizer boundary markers."""
    runs = (
        (sum(1 for _ in group), ch)
        for ch, group in groupby(text)
        if unicodedata.category(ch)[0] in {"P", "S"}
    )
    length, char = max(runs, default=(0, None))
    return {
        "longest_symbol_run": length,
        "repeated_symbol": char,
        "visible_boundary_markers": text.count("▁"),
    }
