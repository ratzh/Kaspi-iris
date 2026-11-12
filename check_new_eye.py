from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_iris import TinyUNet, file_hash, overlay


RUN = (
    Path(__file__).resolve().parent
    / "runs"
    / "iris_v2_20261112_074536_196134"
)

if len(sys.argv) != 2:
    raise SystemExit("Укажи путь к новому файлу *_mask.png.")

mask_path = Path(sys.argv[1])
suffix = "_mask.png"

if not mask_path.name.endswith(suffix):
    raise SystemExit("Нужен файл ручной разметки *_mask.png.")

image_name = mask_path.name[:-len(suffix)] + ".png"
image_path = mask_path.with_name(image_name)

image_bgr = cv2.imread(str(image_path))
manual = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image_bgr is None or manual is None:
    raise SystemExit("Проверь, что фотография и её маска лежат рядом.")

if image_bgr.shape[:2] != manual.shape:
    raise SystemExit("Размеры фотографии и маски не совпадают.")

if not set(np.unique(manual)).issubset({0, 1, 2, 3, 255}):
    raise SystemExit("В маске найдены неизвестные значения классов.")

manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
training_hashes = {item["image_sha256"] for item in manifest["examples"]}

if file_hash(image_path) in training_hashes:
    raise SystemExit("Этот файл уже участвовал в обучении. Выбери новый глаз.")

checkpoint = torch.load(
    RUN / "model.pt",
    map_location="cpu",
    weights_only=True,
)
model = TinyUNet()
model.load_state_dict(checkpoint["state_dict"])
model.eval()

image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
height, width = checkpoint["input_height_width"]
resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0

with torch.inference_mode():
    logits = F.interpolate(
        model(x),
        size=manual.shape,
        mode="bilinear",
        align_corners=False,
    )
    prediction = logits.argmax(dim=1)[0].numpy().astype(np.uint8)
iris_pixels = (prediction == 1).astype(np.uint8)

count, labels, stats, _ = cv2.connectedComponentsWithStats(
    iris_pixels, connectivity=8
)

if count > 1:
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    prediction[(iris_pixels == 1) & (labels != largest)] = 0


valid = manual != 255

for label, name in [(1, "Радужка"), (2, "Зрачок"), (3, "Блики и перекрытия")]:
    expected = (manual == label) & valid
    predicted = (prediction == label) & valid
    intersection = np.count_nonzero(expected & predicted)
    union = np.count_nonzero(expected | predicted)

    if union:
        print(f"{name}: IoU {intersection / union:.1%}")
    else:
        print(f"{name}: нет пикселей для оценки")

preview = np.concatenate(
    [image, overlay(image, manual), overlay(image, prediction)],
    axis=1,
)
output = mask_path.with_name(image_path.stem + "_test_preview.png")

if not cv2.imwrite(str(output), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
    raise SystemExit("Не удалось сохранить картинку сравнения.")

print(f"Картинка сравнения: {output}")