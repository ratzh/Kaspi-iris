from pathlib import Path
import json
import argparse

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_iris import (
    CLASSES,
    DATA,
    IGNORE_LABEL,
    TRAIN_PEOPLE,
    TinyUNet,
    file_hash,
    images_to_tensor,
    overlay,
    resize_rgb,
)


BASE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Оценка сегментации V2 по ручной маске")
parser.add_argument("mask", type=Path, help="путь к файлу *_mask.png")
parser.add_argument("--run", type=Path, help="папка запуска V2")
parser.add_argument(
    "--postprocess", choices=("largest-iris", "center-iris", "none"), default="largest-iris",
    help="выбрать радужку по площади, по площади в центре обрезки или оставить вывод без фильтра",
)
parser.add_argument("--output-dir", type=Path, help="папка для новых превью")
args = parser.parse_args()

candidates = [args.run] if args.run else sorted(
    (BASE / "runs").glob("iris_v2_*"), reverse=True
)

allowed_cohorts = [set(TRAIN_PEOPLE)]
if args.run:
    allowed_cohorts.append(set(TRAIN_PEOPLE) | {"person_0005"})

for run in candidates:
    if not (run / "model.pt").is_file():
        continue
    try:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        examples = manifest["examples"]
        training_people = set(manifest["train_people"])
        if (
            training_people in allowed_cohorts
            and {item["person_id"] for item in examples} == training_people
        ):
            training_hashes = {item["image_sha256"] for item in examples}
            break
    except (OSError, ValueError, KeyError, TypeError):
        continue
else:
    parser.error("Нужен запуск V2 на участниках 1, 3 и 4. Запуск с добавленным №5 укажите явно через --run.")

print(f"Проверяем модель: {run.name}")
mask_path = args.mask
sample_path = mask_path.resolve()
if sample_path.is_relative_to(DATA):
    person = sample_path.relative_to(DATA).parts[0]
    if person in training_people:
        parser.error(f"{person} уже участвовал в обучении.")

suffix = "_mask.png"

if not mask_path.name.endswith(suffix):
    raise SystemExit("Нужен файл ручной разметки *_mask.png.")

image_name = mask_path.name[:-len(suffix)] + ".png"
image_path = mask_path.with_name(image_name)

image_bgr = cv2.imread(str(image_path))
manual = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

if image_bgr is None or manual is None:
    raise SystemExit("Проверь, что фотография и её маска лежат рядом.")

if manual.ndim != 2 or manual.dtype != np.uint8:
    parser.error("Маска должна быть одноканальной 8-битной PNG.")

if image_bgr.shape[:2] != manual.shape:
    raise SystemExit("Размеры фотографии и маски не совпадают.")

if not set(np.unique(manual)).issubset((set(CLASSES) | {IGNORE_LABEL})):
    raise SystemExit("В маске найдены неизвестные значения классов.")

if file_hash(image_path) in training_hashes:
    raise SystemExit("Этот файл уже участвовал в обучении. Выбери новый глаз.")

checkpoint = torch.load(
    run / "model.pt",
    map_location="cpu",
    weights_only=True,
)
if any((
    checkpoint.get("architecture") != "TinyUNet_v1",
    checkpoint.get("input_color") != "RGB",
    checkpoint.get("input_scale") != "divide_by_255",
    checkpoint.get("classes") != CLASSES,
    checkpoint.get("ignore_index") != IGNORE_LABEL,
)):
    parser.error("Архитектура, подготовка входа или классы модели не совпадают с кодом.")

model = TinyUNet()
model.load_state_dict(checkpoint["state_dict"])
model.eval()

image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
resized = resize_rgb(image, checkpoint["input_height_width"])
x = images_to_tensor(resized[np.newaxis])

with torch.inference_mode():
    logits = F.interpolate(
        model(x),
        size=manual.shape,
        mode="bilinear",
        align_corners=False,
    )
    prediction = logits.argmax(dim=1)[0].numpy().astype(np.uint8)
print(f"Постобработка: {args.postprocess}")
if args.postprocess != "none":
    iris_pixels = (prediction == 1).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        iris_pixels, connectivity=8
    )

    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if args.postprocess == "center-iris":
            height, width = labels.shape
            center = labels[height // 4:height - height // 4, width // 4:width - width // 4]
            areas = np.bincount(center.ravel(), minlength=count)[1:]
        selected = 1 + int(np.argmax(areas)) if areas.any() else 0
        prediction[(iris_pixels == 1) & (labels != selected)] = 0

valid = manual != IGNORE_LABEL
print(f"Пикселей исключено из IoU: {np.count_nonzero(~valid)}")

for label, name in [(1, "Радужка"), (2, "Зрачок"), (3, "Блики и перекрытия")]:
    expected = (manual == label) & valid
    predicted = (prediction == label) & valid
    intersection = np.count_nonzero(expected & predicted)
    union = np.count_nonzero(expected | predicted)

    details = f"разметка: {np.count_nonzero(expected)}, прогноз: {np.count_nonzero(predicted)}"
    if union:
        print(f"{name}: IoU {intersection / union:.1%} ({details})")
    else:
        print(f"{name}: нет пикселей для оценки")

preview = np.concatenate(
    [image, overlay(image, manual), overlay(image, prediction)],
    axis=1,
)
default_dir = run / {
    "largest-iris": "evaluation",
    "center-iris": "evaluation_center",
    "none": "evaluation_raw",
}[args.postprocess]
output_dir = (args.output_dir or default_dir) / image_path.parent.name
output_dir.mkdir(parents=True, exist_ok=True)
output = output_dir / (image_path.stem + "_test_preview.png")

preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
if output.exists():
    if not np.array_equal(cv2.imread(str(output)), preview_bgr):
        raise SystemExit(f"Превью уже существует и отличается: {output}. Укажи --output-dir.")
elif not cv2.imwrite(str(output), preview_bgr):
    raise SystemExit("Не удалось сохранить картинку сравнения.")

print(f"Картинка сравнения: {output}")
