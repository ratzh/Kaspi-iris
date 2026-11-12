from pathlib import Path
import math
import cv2
import iris
from iris.io.dataclasses import IrisTemplate

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "data/cust-iris/CUST-Iris/CUST-Iris-V1"

names = [
    "100_1_1.jpg",
    "100_1_2.jpg",
    "101_1_1.jpg",
]

pipeline = iris.IRISPipeline()
matcher = iris.HammingDistanceMatcher(normalise=False)
templates = {}

# Временно используем right для всех трёх снимков.
# Соответствие глаза №1 стороне L/R ещё нужно уточнить.
for name in names:
    image = cv2.imread(str(FOLDER / name), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise RuntimeError(f"Не удалось прочитать {name}")

    print(f"Обрабатываем {name}...", flush=True)

    result = pipeline(
        iris.IRImage(
            img_data=image,
            image_id=name,
            eye_side="right",
        )
    )

    if result.get("error") is not None:
        print("Ошибка:", result["error"])
        raise SystemExit(1)

    template = result.get("iris_template")
    if template is None:
        raise RuntimeError(f"Шаблон не получен: {name}")

    if isinstance(template, dict):
        template = IrisTemplate.deserialize(template)

    templates[name] = template
    print("Шаблон получен.", flush=True)

same = float(matcher.run(
    templates["100_1_1.jpg"],
    templates["100_1_2.jpg"],
))

different = float(matcher.run(
    templates["100_1_1.jpg"],
    templates["101_1_1.jpg"],
))

if not all(math.isfinite(x) for x in [same, different]):
    raise RuntimeError("Matcher вернул некорректное расстояние")

print()
print(f"Один глаз, разные снимки: {same:.6f}")
print(f"Разные участники:         {different:.6f}")
