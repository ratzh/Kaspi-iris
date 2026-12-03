"""Offline iPhone RGB demo with a gallery from the first capture session."""
import argparse
import html
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import iris
from iris.io.dataclasses import IrisTemplate

from evaluate_rgb import guide_box, centered_box


BASE = Path(__file__).resolve().parent
DATA = BASE / "data/single_eye_rgb/samples"
MODEL = BASE / "models/vis_irisformer"


def prepare(folder, pipeline, output):
    metadata = json.loads((folder / "metadata.json").read_text())
    side = metadata["anatomical_eye_side"]
    sample = folder.name
    original = folder / "frame.png"
    full = cv2.imread(str(original), cv2.IMREAD_GRAYSCALE)
    if full is None:
        raise ValueError(f"Не удалось открыть кадр: {original}")
    bounds = guide_box(full.shape, metadata)
    attempts = {}

    def process(pixels, method):
        result = pipeline(iris.IRImage(img_data=pixels, image_id=sample, eye_side=side))
        template = result.get("iris_template")
        if template is None:
            attempts[method] = (result.get("error") or {}).get("error_type", "MissingTemplate")
        return template

    fallback_box = bounds
    guide = folder / "guide_eye.png"
    pixels = cv2.imread(str(guide), 0) if guide.is_file() else None
    if pixels is None:
        x, y, right, bottom = bounds
        pixels = full[y:bottom, x:right].copy()
    method = "Рамка"
    template = process(pixels, method)
    if template is None:
        process(full, "Исходный кадр для поиска центра")
        segmentation = pipeline.call_trace["segmentation_binarization"]
        fallback = centered_box(segmentation[0].iris_mask, bounds) if segmentation is not None else None
        if fallback is not None:
            fallback_box = fallback
            x, y, right, bottom = fallback
            method = "Центрирование"
            pixels = full[y:bottom, x:right].copy()
            template = process(pixels, method)
    if template is None:
        x, y, right, bottom = fallback_box
        width, height = round((right - x) * 0.8), round((bottom - y) * 0.8)
        x, y = round((x + right - width) / 2), round((y + bottom - height) / 2)
        method = "Тесная обрезка"
        pixels = full[y:y + height, x:x + width].copy()
        template = process(pixels, method)

    row = {
        "person": metadata["person_id"], "session": metadata["session_id"], "side": side,
        "original": os.path.relpath(original, output), "method": method, "attempts": attempts,
    }
    crop = f"crops/{sample}.png"
    if not cv2.imwrite(str(output / crop), pixels):
        raise OSError(f"Не удалось сохранить {crop}")
    row["crop"] = crop
    if template is None:
        row["error"] = attempts[method]
        return row, None
    norm = pipeline.call_trace["normalization"].normalized_image
    if not cv2.imwrite(str(output / f"{sample}.png"), norm):
        raise OSError(f"Не удалось сохранить развёртку {sample}")
    return row, IrisTemplate.deserialize(template) if isinstance(template, dict) else template


def write_demo(output):
    report = json.loads((output / "report.json").read_text())
    frames = report["frames"]
    cards = []
    counts = {"accepted_for_comparison": 0, "correct_first": 0, "rejected": 0}
    for sample in report["probes"]:
        row = frames[sample]
        scores = {}
        for pair in report["pairs"]:
            if pair["a"] == sample:
                person = frames[pair["b"]]["person"]
                score = pair["vis_irisformer"]
                if math.isfinite(score):
                    scores[person] = max(scores.get(person, -1), score)
        if len(scores) < 2:
            counts["rejected"] += 1
            finding = f"Кадр отклонён · {row.get('error', 'мало пригодных профилей для сравнения')}"
        else:
            counts["accepted_for_comparison"] += 1
            ranking = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            correct = ranking[0][0] == row["person"] and ranking[0][1] > ranking[1][1]
            counts["correct_first"] += int(correct)
            finding = f"Первый кандидат — №{int(ranking[0][0].split('_')[-1])}"
            finding += " · верно" if correct else " · ошибка или ничья"
            finding += " · " + " / ".join(
                f"№{int(person.split('_')[-1])} {score:.4f}" for person, score in ranking
            )
        figures = [(row["original"], "Кадр iPhone"), (row["crop"], "Обрезка")]
        if (output / f"{sample}.png").exists():
            figures.append((f"{sample}.png", "Развёртка радужки"))
        images = "".join(
            f'<figure><img src="{html.escape(path, quote=True)}" alt="{label}"><figcaption>{label}</figcaption></figure>'
            for path, label in figures
        )
        person = int(row["person"].split("_")[-1])
        cards.append(
            f'<article><h2>Снимок №{person} · {sample[:8]}</h2>'
            f'<p>{html.escape(row["method"])} · {html.escape(finding)}</p><div>{images}</div></article>'
        )

    intro = (
        f'Проверено кадров: {len(report["probes"])}. Пригодны для сравнения: '
        f'{counts["accepted_for_comparison"]}. Правильный первый кандидат: '
        f'{counts["correct_first"]}. Отклонено до сравнения: {counts["rejected"]}.'
    )
    page = (
        '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Kaspi Iris · RGB</title><style>'
        'body{font:16px system-ui;background:#121720;color:#eef2f7;max-width:66rem;margin:auto;padding:1.5rem}'
        'article{background:#1d2634;padding:1rem;margin:1rem 0;border-radius:12px}'
        'h2{font-size:1.15rem}article div{display:flex;gap:1rem;flex-wrap:wrap}'
        'figure{margin:0}img{max-width: min(100%,320px);max-height:220px;display:block}a{color:#8bdcd0}'
        '</style><h1>Kaspi Iris · поиск по снимку iPhone</h1>'
        f'<p>{html.escape(intro)}</p>'
        '<p>Эталоны из первого сеанса, проверочные кадры из второго. Экспериментальное ранжирование без порога допуска.</p>'
        + "".join(cards) + '<p><a href="report.json">Полный отчёт JSON</a></p></html>'
    )
    (output / "demo.html").write_text(page, encoding="utf-8")
    print(intro)
    print(f"Открыть: {output / 'demo.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, help="папка одного снимка с frame.png и metadata.json")
    args = parser.parse_args()
    checkpoint = MODEL / "sota.pth"
    source = MODEL / "source"
    if not checkpoint.is_file() or not (source / "model/Transformers/VIT/mae.py").is_file():
        parser.error(f"Нужны веса и исходники VIS-IrisFormer в {MODEL}.")
    subjects = ("person_0003", "person_0004")
    gallery = [p.parent for person in subjects for p in sorted((DATA / person / "session_01").glob("*/metadata.json"))]
    probes = [args.probe.resolve()] if args.probe else [
        p.parent for person in subjects for p in sorted((DATA / person / "session_02").glob("*/metadata.json"))
    ]
    if set(gallery) & set(probes):
        parser.error("Проверочный кадр входит в эталоны первого сеанса.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = BASE / "runs" / f"rgb_defense_demo_{stamp}"
    (output / "crops").mkdir(parents=True)
    pipeline = iris.IRISPipeline()
    matcher = iris.HammingDistanceMatcher(normalise=False)
    frames, templates = {}, {}
    for folder in gallery + probes:
        row, template = prepare(folder, pipeline, output)
        frames[folder.name] = row
        if template is not None:
            templates[folder.name] = template
        print(folder.name[:8], row["method"], row.get("error", "OK"), flush=True)
    pairs = []
    for probe in probes:
        for reference in gallery:
            a, b = probe.name, reference.name
            if a in templates and b in templates and frames[a]["side"] == frames[b]["side"]:
                pairs.append({
                    "a": a, "b": b, "side": frames[a]["side"],
                    "same": frames[a]["person"] == frames[b]["person"],
                    "open_iris": float(matcher.run(templates[a], templates[b])),
                })
    (output / "inputs.json").write_text(json.dumps({
        "frames": frames, "pairs": pairs, "probes": [p.name for p in probes],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if pairs:
        subprocess.run([
            str(BASE / ".venv-selfie/bin/python"), str(BASE / "evaluate_vis_rgb.py"),
            "compare", str(output), str(source), str(checkpoint),
        ], check=True)
    else:
        (output / "report.json").write_bytes((output / "inputs.json").read_bytes())
    write_demo(output)


if __name__ == "__main__":
    main()
