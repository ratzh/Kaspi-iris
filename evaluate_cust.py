from pathlib import Path
from collections import defaultdict
from itertools import combinations
import math
import re

import cv2
import iris
import numpy as np
from iris.io.dataclasses import IrisTemplate

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "data/cust-iris/CUST-Iris/CUST-Iris-V1"

groups = defaultdict(list)

for path in FOLDER.glob("*.jpg"):
    match = re.fullmatch(r"(\d+)_(\d+)_(\d+)", path.stem)
    if match:
        person, eye, shot = map(int, match.groups())
        if eye == 1:
            groups[person].append((shot, path))

people = sorted(
    person for person, photos in groups.items()
    if len(photos) >= 4
)[:10]

if len(people) < 10:
    raise RuntimeError("Не найдено 10 участников с четырьмя снимками")

print("Участники:", people, flush=True)
print("Загрузка pipeline...", flush=True)

pipeline = iris.IRISPipeline()
matcher = iris.HammingDistanceMatcher(normalise=False)

templates = []
failed = []

for person in people:
    photos = sorted(groups[person])[:4]

    for shot, path in photos:
        print(f"Обрабатываем {path.name}...", flush=True)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            failed.append(path.name)
            print("  Не удалось прочитать изображение")
            continue

        result = pipeline(
            iris.IRImage(
                img_data=image,
                image_id=path.name,
                eye_side="right",
            )
        )

        if result.get("error") is not None:
            failed.append(path.name)
            print("  Ошибка:", result["error"])
            continue

        template = result.get("iris_template")
        if template is None:
            failed.append(path.name)
            print("  Шаблон отсутствует")
            continue

        if isinstance(template, dict):
            template = IrisTemplate.deserialize(template)

        templates.append((person, path.name, template))

same = []
different = []
invalid_pairs = 0

print("Сравниваем шаблоны...", flush=True)

for first, second in combinations(templates, 2):
    distance = float(matcher.run(first[2], second[2]))

    if not math.isfinite(distance):
        invalid_pairs += 1
        continue

    if first[0] == second[0]:
        same.append(distance)
    else:
        different.append(distance)

print("\nРЕЗУЛЬТАТЫ")
print(f"Получено шаблонов: {len(templates)}/40")
print(f"Неудачных изображений: {len(failed)}")
print(f"Некорректных сравнений: {invalid_pairs}")

for label, values in [
    ("Один глаз", same),
    ("Разные участники", different),
]:
    if values:
        print(
            f"{label}: пар={len(values)}, "
            f"min={min(values):.6f}, "
            f"mean={np.mean(values):.6f}, "
            f"max={max(values):.6f}"
        )

if same and different:
    if max(same) < min(different):
        threshold = (max(same) + min(different)) / 2
        print("\nНа этой выборке расстояния не пересекаются.")
        print(f"Пробный порог: {threshold:.6f}")
    else:
        # Выбираем порог с наименьшей средней долей
        # ложных совпадений и ложных несовпадений.
        scores = sorted(set(same + different))
        candidates = [
            math.nextafter(scores[0], -math.inf),
            *[
                (a + b) / 2
                for a, b in zip(scores, scores[1:])
            ],
            math.nextafter(scores[-1], math.inf),
        ]

        def error_rates(threshold):
            false_match = np.mean(np.array(different) < threshold)
            false_nonmatch = np.mean(np.array(same) >= threshold)
            return float(false_match), float(false_nonmatch)

        threshold = min(
            candidates,
            key=lambda t: sum(error_rates(t)) / 2,
        )
        print("\nРасстояния пересекаются.")
        print(f"Пробный порог: {threshold:.6f}")

    false_match = sum(x < threshold for x in different)
    false_nonmatch = sum(x >= threshold for x in same)

    print(
        f"Ложных совпадений: "
        f"{false_match}/{len(different)}"
    )
    print(
        f"Ложных несовпадений: "
        f"{false_nonmatch}/{len(same)}"
    )
    print("Это подбор порога на тех же данных, не независимый тест.")

if failed:
    print("Не обработались:", ", ".join(failed))