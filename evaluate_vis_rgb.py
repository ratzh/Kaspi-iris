"""Compare VIS-IrisFormer and Open-IRIS using the same RGB iris strips."""
import argparse
import json
from itertools import combinations
from pathlib import Path


def export_strips(report_path, output, excluded, recovery_path=None):
    import cv2
    import iris
    from iris.io.dataclasses import IrisTemplate

    report = json.loads(report_path.read_text())
    dataset = Path(report["dataset"])
    modes = report["modes"]
    fixed = modes["guide_crop"]["frames"] + modes["guide_estimate"]["frames"]
    centered = {row["id"]: row for row in modes["guide_centered"]["frames"] if "error" not in row}
    recovered = {}
    if recovery_path is not None:
        recovery = json.loads(recovery_path.read_text())
        previous = json.loads(Path(recovery["baseline"]).read_text())
        if Path(previous["source_report"]).resolve() != report_path.resolve():
            raise ValueError("Восстановленные кадры относятся к другому отчёту RGB.")
        if set(previous["excluded_prefixes"]) != set(excluded):
            raise ValueError("Список исключённых кадров должен совпадать с исходным прогоном.")
        full_frames = {row["id"]: row for row in modes["frame_auto"]["frames"]}
        recovered = {
            row["id"]: {**full_frames[row["id"]], "crop_bbox_xyxy": row["variants"]["tighter"]["box"]}
            for row in recovery["frames"] if row["variants"]["tighter"]["passed"]
        }

    pipeline = iris.IRISPipeline()
    matcher = iris.HammingDistanceMatcher(normalise=False)
    templates = {}
    frames = {}
    output.mkdir(parents=True, exist_ok=False)
    for base in fixed:
        sample = base["id"]
        if any(sample.startswith(prefix) for prefix in excluded):
            continue
        row = base if "error" not in base else centered.get(sample) or recovered.get(sample)
        frames[sample] = {key: base[key] for key in ("person", "side", "session")}
        if row is None:
            frames[sample]["error"] = base["error"]
            continue

        image = cv2.imread(str(dataset / row["image"]), cv2.IMREAD_GRAYSCALE)
        if "crop_bbox_xyxy" in row:
            left, top, right, bottom = row["crop_bbox_xyxy"]
            image = image[top:bottom, left:right].copy()
        result = pipeline(iris.IRImage(img_data=image, image_id=sample, eye_side=row["side"]))
        template = result.get("iris_template")
        if template is None:
            frames[sample]["error"] = (result.get("error") or {}).get("error_type", "MissingTemplate")
            continue
        templates[sample] = IrisTemplate.deserialize(template) if isinstance(template, dict) else template
        normalized = pipeline.call_trace["normalization"].normalized_image
        if not cv2.imwrite(str(output / f"{sample}.png"), normalized):
            raise OSError(f"Не удалось сохранить развёртку {sample}")

    pairs = []
    for a, b in combinations(templates, 2):
        first, second = frames[a], frames[b]
        same = first["person"] == second["person"]
        if first["side"] != second["side"] or (same and first["session"] == second["session"]):
            continue
        pairs.append({"a": a, "b": b, "same": same, "side": first["side"],
                      "open_iris": float(matcher.run(templates[a], templates[b]))})
    (output / "inputs.json").write_text(json.dumps({
        "source_report": str(report_path.resolve()), "excluded_prefixes": excluded,
        "frames": frames, "pairs": pairs,
        "recovery_report": str(recovery_path.resolve()) if recovery_path else None,
    }, indent=2) + "\n")
    print(f"Развёртки: {len(templates)}/{len(frames)}. Сопоставимые пары: {len(pairs)}.")


def encode_strips(paths, source, checkpoint):
    import codecs
    import collections
    import pickle
    import sys
    import types

    import numpy as np
    import torch
    from PIL import Image

    class CheckpointUnpickler(pickle.Unpickler):
        allowed = {
            ("_codecs", "encode"): codecs.encode,
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("numpy", "dtype"): np.dtype,
            ("numpy._core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("torch", "FloatStorage"): torch.FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
        }


        def find_class(self, module, name):
            if (module, name) not in self.allowed:
                raise pickle.UnpicklingError(f"Unexpected checkpoint global: {module}.{name}")
            return self.allowed[module, name]

    restricted = types.ModuleType("restricted_checkpoint_pickle")
    restricted.Unpickler = CheckpointUnpickler

    sys.path.insert(0, str(source.resolve()))
    from model.Transformers.VIT.mae import MAEVisionTransformers

    torch.set_num_threads(4)
    model = MAEVisionTransformers(
        encoder_dim=768, encoder_depth=12, encoder_heads=12, num_classes=1,
        mask_ratio=0, ft_pool="map", pos_embed="rope2d",
    )
    weights = torch.load(checkpoint, map_location="cpu", pickle_module=restricted, weights_only=False)
    state = {key: value for key, value in weights["mae_model"].items() if "ft" not in key}
    loaded = model.load_state_dict(state, strict=False)
    if any(key.startswith("Encoder.") and "ft" not in key for key in loaded.missing_keys):
        raise ValueError(f"В файле не хватает параметров кодировщика: {loaded.missing_keys}")
    if any(key.startswith("Encoder.") for key in loaded.unexpected_keys):
        raise ValueError(f"Неожиданные параметры кодировщика: {loaded.unexpected_keys}")

    model.eval()
    features = {}
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as image:
                x = np.asarray(image.convert("RGB").resize((512, 64), Image.Resampling.BILINEAR)).copy()
            tensor = torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255.0
            features[path.stem] = model.Encoder.autoencoder(tensor, train=False, mask_index=None)[0]
    return features


def compare(output, source, checkpoint):
    import numpy as np
    import torch
    from torch.nn.functional import cosine_similarity

    features = encode_strips(sorted(output.glob("*.png")), source, checkpoint)
    data = json.loads((output / "inputs.json").read_text())
    with torch.inference_mode():
        for pair in data["pairs"]:
            pair["vis_irisformer"] = float(cosine_similarity(features[pair["a"]], features[pair["b"]], dim=-1).mean())

    summary = {}
    for side in ("left", "right"):
        pairs = [row for row in data["pairs"] if row["side"] == side]
        summary[side] = {}
        for method, direction in (("open_iris", -1), ("vis_irisformer", 1)):
            same = np.array([row[method] for row in pairs if row["same"]])
            other = np.array([row[method] for row in pairs if not row["same"]])
            result = {"same_pairs": int(same.size), "different_pairs": int(other.size)}
            if same.size and other.size:
                gaps = direction * (same[:, None] - other)
                result.update(same_range=[float(same.min()), float(same.max())],
                              different_range=[float(other.min()), float(other.max())],
                              auc=float((gaps > 0).mean() + 0.5 * (gaps == 0).mean()))
            summary[side][method] = result
    data["summary"] = summary
    data["checkpoint"] = str(checkpoint.resolve())
    with (output / "report.json").open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    export = commands.add_parser("export")
    export.add_argument("rgb_report", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--exclude", nargs="*", default=[])
    export.add_argument("--recovery-report", type=Path)
    evaluate = commands.add_parser("compare")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("source", type=Path)
    evaluate.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.step == "export":
        export_strips(args.rgb_report, args.output, args.exclude, args.recovery_report)
    else:
        compare(args.output, args.source, args.checkpoint)


if __name__ == "__main__":
    main()
