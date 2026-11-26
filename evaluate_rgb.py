import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import cv2
import iris
import numpy as np
from iris.io.dataclasses import IrisTemplate, NoiseMask
from iris.io.errors import MaskTooSmallError, NormalizationError, SharpnessEstimationError
from iris.nodes.matcher.utils import get_bitcounts, hamming_distance


BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "single_eye_rgb" / "samples"


def compare(rows, templates, matcher):
    settings = matcher.params
    pairs = {"same_eye_cross_session": [], "different_people": []}
    for first, second in combinations(rows, 2):
        a, b = first["id"], second["id"]
        if first["person"] != second["person"]:
            kind = "different_people"
        elif first["side"] == second["side"] and first["session"] != second["session"]:
            kind = "same_eye_cross_session"
        else:
            continue

        pair = {"a": a, "b": b, "same_side": first["side"] == second["side"]}
        if a in templates and b in templates:
            probe, gallery = templates[a], templates[b]
            distance, shift = hamming_distance(
                probe, gallery,
                rotation_shift=settings.rotation_shift,
                normalise=settings.normalise,
                norm_mean=settings.norm_mean,
                norm_gradient=settings.norm_gradient,
                separate_half_matching=settings.separate_half_matching,
                weights=settings.weights,
            )
            _, common_masks = get_bitcounts(probe, gallery, shift)
            common_bits = sum(int(mask.sum()) for mask in common_masks)
            if common_bits and math.isfinite(distance):
                pair.update(distance=float(distance), common_bits=common_bits,
                            shift_columns=int(shift),
                            at_shift_limit=abs(shift) == settings.rotation_shift)
        pairs[kind].append(pair)

    summary = {}
    for kind, items in pairs.items():
        scored = [row for row in items if "distance" in row]
        scores = [row["distance"] for row in scored]
        summary[kind] = {"attempted": len(items), "scored": len(scores),
                         "same_side_scored": sum(row["same_side"] and "distance" in row for row in items)}
        if scores:
            summary[kind].update(min=min(scores), median=float(np.median(scores)), max=max(scores))
            common = [row["common_bits"] for row in scored]
            summary[kind].update(
                min_common_bits=min(common), median_common_bits=float(np.median(common)),
                max_common_bits=max(common), at_shift_limit=sum(row["at_shift_limit"] for row in scored),
            )
    return {"summary": summary, "pairs": pairs}


def with_manual_mask(pipeline, image, mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != image.img_data.shape or mask.dtype != np.uint8:
        raise ValueError("Неверные размер или формат ручной маски")
    if not np.all(np.isin(mask, (0, 1, 2, 3, 255))):
        raise ValueError("Неизвестные классы в ручной маске")

    trace = pipeline.call_trace
    nodes = pipeline.nodes
    noise = NoiseMask(mask=trace["noise_masks_aggregation"].mask | (mask != 1))
    norm = nodes["normalization"](
        image=image,
        noise_mask=noise,
        extrapolated_contours=trace["geometry_estimation"],
        eye_orientation=trace["eye_orientation"],
    )
    nodes["sharpness_estimation"](normalization_output=norm)
    response = nodes["filter_bank"](normalization_output=norm)
    refined = nodes["iris_response_refinement"](response=response)
    return nodes["encoder"](response=refined)


def guide_box(shape, metadata):
    if "guide_crop_bbox_xyxy" in metadata:
        return metadata["guide_crop_bbox_xyxy"]
    height, width = shape
    scale = metadata["guide_scale_percent"] / 100
    half_width = width * scale * 0.6
    half_height = width * scale / 2.6 * 0.8
    return [
        max(0, math.floor(width / 2 - half_width)),
        max(0, math.floor(height / 2 - half_height)),
        min(width, math.ceil(width / 2 + half_width)),
        min(height, math.ceil(height / 2 + half_height)),
    ]


def centered_box(iris_mask, box):
    count, _, stats, centers = cv2.connectedComponentsWithStats(iris_mask.astype(np.uint8))
    if count <= 1:
        return None
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    frame_height, frame_width = iris_mask.shape
    gx, gy = (left + right) / 2, (top + bottom) / 2
    offsets = centers[1:] - (gx, gy)
    distances = np.hypot(offsets[:, 0] / width, offsets[:, 1] / height)
    areas = stats[1:, cv2.CC_STAT_AREA]
    eligible = (distances <= 1.0) & (areas >= max(25, areas.max() / 4))
    if not eligible.any():
        return None
    x, y = centers[1:][np.argmin(np.where(eligible, distances, np.inf))]
    start_x = min(max(0, round(x - width / 2)), frame_width - width)
    start_y = min(max(0, round(y - height / 2)), frame_height - height)
    return [start_x, start_y, start_x + width, start_y + height]


def main():
    parser = argparse.ArgumentParser(description="Сравнение RGB-снимков одного и разных глаз")
    parser.add_argument("--dataset", type=Path, default=DATA)
    args = parser.parse_args()
    paths = sorted(args.dataset.glob("person_*/session_*/*/metadata.json"))
    if not paths:
        parser.error("В каталоге нет сохранённых снимков с metadata.json.")

    pipeline = iris.IRISPipeline()
    matcher = iris.HammingDistanceMatcher(normalise=False)
    templates = {mode: {} for mode in (
        "frame_auto", "crop_auto", "crop_manual_pixels", "guide_crop", "guide_estimate", "guide_centered",
    )}
    records = {mode: [] for mode in templates}

    for index, path in enumerate(paths, start=1):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        person, session, sample = path.relative_to(args.dataset).parts[:3]
        side = metadata["anatomical_eye_side"]
        if side not in {"right", "left"}:
            raise ValueError(f"Не указана сторона глаза: {path}")
        if (person, session, sample) != (metadata["person_id"], metadata["session_id"], metadata["sample_id"]):
            raise ValueError(f"Путь не соответствует метаданным: {path}")
        base_row = {"id": sample, "person": person, "session": session, "side": side}
        guide_file = path.with_name("guide_eye.png")
        guide_input = ("guide_crop", guide_file.name) if guide_file.is_file() else ("guide_estimate", "frame.png")
        iris_mask = None
        for mode, name in (
            ("frame_auto", "frame.png"), ("crop_auto", f"image_{side}.png"), guide_input,
            ("guide_centered", "frame.png"),
        ):
            file = path.with_name(name)
            if mode == "crop_auto" and not file.exists():
                continue
            row = {**base_row, "image": str(file.relative_to(args.dataset))}
            records[mode].append(row)
            mask_path = file.with_name(file.stem + "_mask.png")
            use_manual = mode == "crop_auto" and mask_path.is_file()
            if use_manual:
                mask_row = row.copy()
                records["crop_manual_pixels"].append(mask_row)
            pixels = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if mode in {"guide_estimate", "guide_centered"} and pixels is not None:
                box = guide_box(pixels.shape, metadata)
                if mode == "guide_centered":
                    box = centered_box(iris_mask, box) if iris_mask is not None else None
                    if box is None:
                        row["error"] = "IrisCenterNotFound"
                        continue
                left, top, right, bottom = box
                row["crop_bbox_xyxy"] = box
                pixels = pixels[top:bottom, left:right].copy()
            if pixels is None:
                row["error"] = "ImageReadError"
            else:
                image = iris.IRImage(img_data=pixels, image_id=sample, eye_side=side)
                result = pipeline(image)
                if mode == "frame_auto":
                    segmentation = pipeline.call_trace["segmentation_binarization"]
                    if segmentation is not None:
                        iris_mask = segmentation[0].iris_mask
                template = result.get("iris_template")
                if template is None:
                    error = result.get("error") or {}
                    row.update(error=error.get("error_type", "MissingTemplate"), detail=error.get("message"))
                else:
                    templates[mode][sample] = IrisTemplate.deserialize(template) if isinstance(template, dict) else template
            if use_manual:
                if "error" in row:
                    mask_row.update(error="AutomaticGeometryUnavailable", detail=row["error"])
                else:
                    try:
                        templates["crop_manual_pixels"][sample] = with_manual_mask(pipeline, image, mask_path)
                    except (SharpnessEstimationError, MaskTooSmallError, NormalizationError, ValueError) as error:
                        mask_row.update(error=type(error).__name__, detail=str(error))
        if index % 10 == 0 or index == len(paths):
            print(f"Кадры {index}/{len(paths)}", flush=True)

    report = {"iris_version": iris.__version__, "dataset": str(args.dataset.resolve()), "modes": {}}
    for mode, rows in records.items():
        report["modes"][mode] = {
            "attempted": len(rows),
            "templates": len(templates[mode]),
            "failures": dict(Counter(row["error"] for row in rows if "error" in row)),
            "frames": rows,
            **compare(rows, templates[mode], matcher),
        }
    shared = [row for row in records["crop_manual_pixels"] if row["id"] in templates["crop_manual_pixels"]]
    report["common_crops"] = {
        mode: compare(shared, templates[mode], matcher) for mode in ("crop_auto", "crop_manual_pixels")
    }
    guide_templates = templates["guide_crop"] | templates["guide_estimate"]
    guide_rows = records["guide_crop"] + records["guide_estimate"]
    shared_guides = [row for row in guide_rows if row["id"] in guide_templates and row["id"] in templates["guide_centered"]]
    report["common_guides"] = {
        "fixed": compare(shared_guides, guide_templates, matcher),
        "centered": compare(shared_guides, templates["guide_centered"], matcher),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = BASE / "runs" / f"rgb_evaluation_{stamp}"
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for mode, result in report["modes"].items():
        print(mode, f'{result["templates"]}/{result["attempted"]}', result["failures"], result["summary"])
    print(f"Отчёт: {output / 'report.json'}")


if __name__ == "__main__":
    main()
