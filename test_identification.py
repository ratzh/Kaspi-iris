from pathlib import Path
from collections import defaultdict
import math
import re

import cv2
import iris
from iris.io.dataclasses import IrisTemplate

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "data/cust-iris/CUST-Iris/CUST-Iris-V1"
THRESHOLD = 0.345085

groups = defaultdict(list)

for path in FOLDER.glob("*.jpg"):
    match = re.fullmatch(r"(\d+)_(\d+)_(\d+)", path.stem)
    if match:
        person, eye, shot = map(int, match.groups())
        if eye == 1:
            groups[person].append((shot, path))

eligible = sorted(
    person for person, photos in groups.items()
    if len(photos) >= 4
)

if len(eligible) < 60:
    raise RuntimeError("Нужно минимум 60 участников")

# Первые 10 уже использовали для подбора порога.
excluded = eligible[:10]
registered = eligible[10:50]
unknown = eligible[50:60]

print("Исключены из теста:", excluded)
print("Зарегистрированы:", registered)
print("Неизвестные:", unknown)
print("Загрузка pipeline...", flush=True)

pipeline = iris.IRISPipeline()
matcher = iris.HammingDistanceMatcher(normalise=False)


def extract(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Не удалось прочитать {path.name}")

    result = pipeline(
        iris.IRImage(
            img_data=image,
            image_id=path.name,
            eye_side="right",
        )
    )

    if result.get("error") is not None:
        raise RuntimeError(f"{path.name}: {result['error']}")

    template = result.get("iris_template")
    if template is None:
        raise RuntimeError(f"Нет шаблона: {path.name}")

    if isinstance(template, dict):
        template = IrisTemplate.deserialize(template)

    return template


# Один регистрационный снимок на человека.
gallery = {}
probes = []
failed = []

for index, person in enumerate(registered + unknown, start=1):
    photos = sorted(groups[person])[:4]
    is_registered = person in registered

    for photo_index, (_, path) in enumerate(photos):
        print(
            f"[Участник {index}/50] {path.name}",
            flush=True,
        )

        try:
            template = extract(path)
        except Exception as error:
            failed.append(path.name)
            print("ОШИБКА:", error, flush=True)
            continue

        if is_registered and photo_index == 0:
            gallery[person] = template
        else:
            probes.append((person, path.name, template, is_registered))

# Не считаем полноценный тест, если не созданы все 40 эталонов.
if len(gallery) != 40:
    raise RuntimeError(
        f"Создано только {len(gallery)}/40 эталонов. "
        "Пришли ошибки обработки."
    )

correct = 0
wrong_person = 0
known_rejected = 0
unknown_rejected = 0
unknown_accepted = 0
invalid = 0

print("\nПОИСК ПО 40 ЭТАЛОНАМ", flush=True)

for person, name, probe, is_registered in probes:
    scores = []

    for candidate, reference in gallery.items():
        distance = float(matcher.run(probe, reference))
        if math.isfinite(distance):
            scores.append((distance, candidate))

    # При неполном сравнении результат не учитываем как корректный.
    if len(scores) != len(gallery):
        invalid += 1
        print(name, "— некорректное сравнение", flush=True)
        continue

    best_distance, best_person = min(scores)
    accepted = best_distance < THRESHOLD

    if is_registered:
        if not accepted:
            known_rejected += 1
            status = "СВОЙ ОТКЛОНЁН"
        elif best_person == person:
            correct += 1
            status = "ВЕРНО"
        else:
            wrong_person += 1
            status = "ОШИБОЧНОЕ ИМЯ"
    else:
        if accepted:
            unknown_accepted += 1
            status = "ЧУЖОЙ ДОПУЩЕН"
        else:
            unknown_rejected += 1
            status = "ЧУЖОЙ ОТКЛОНЁН"

    print(
        f"{name}: {status}, "
        f"ближайший ID={best_person}, "
        f"distance={best_distance:.6f}",
        flush=True,
    )

print("\nИТОГИ")
print("Эталонов:", len(gallery))
print("Порог:", THRESHOLD)
print("Правильно определены свои:", correct)
print("Своим присвоено чужое имя:", wrong_person)
print("Свои отклонены:", known_rejected)
print("Неизвестные правильно отклонены:", unknown_rejected)
print("Неизвестные ошибочно допущены:", unknown_accepted)
print("Не обработались изображения:", len(failed))
print("Некорректных поисков:", invalid)