import sys
import math
from pathlib import Path
from getpass import getpass

import cv2
import iris
import psycopg
from iris.io.dataclasses import IrisTemplate

BASE = Path(__file__).resolve().parent
THRESHOLD = 0.345085

if len(sys.argv) != 2:
    raise SystemExit(
        "Запуск: ./.venv310/bin/python identify_person.py путь_к_снимку"
    )

path = Path(sys.argv[1])
if not path.is_absolute():
    path = BASE / path

image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
if image is None:
    raise SystemExit(f"Не удалось прочитать: {path}")

password = getpass("Пароль PostgreSQL: ")

with psycopg.connect(
    host="localhost",
    port=5432,
    dbname="kaspi_db",
    user="postgres",
    password=password,
    connect_timeout=10,
) as conn:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                b.iris_template,
                b.encoder_version,
                b.processing_eye_side,
                b.source_subject_id,
                u.user_id,
                u.full_name,
                u.email,
                u.phone
            FROM public.user_biometrics AS b
            JOIN public.users AS u ON u.user_id = b.user_id
            WHERE b.source_dataset = %s
              AND b.source_eye_index = %s
            """,
            ("CUST-Iris-V1", 1),
        )
        rows = cur.fetchall()

if not rows:
    raise SystemExit("В базе нет эталонов CUST-Iris")

if any(
    row[1] != iris.__version__ or row[2] != "right"
    for row in rows
):
    raise SystemExit("Версия или настройки эталонов отличаются")

print("Обрабатываем снимок...", flush=True)
pipeline = iris.IRISPipeline()

result = pipeline(
    iris.IRImage(
        img_data=image,
        image_id=path.name,
        eye_side="right",
    )
)

error = result.get("error")
if error is not None:
    print("Снимок не прошёл обработку. Повторите съёмку.")
    print("Причина:", error.get("message", error))
    raise SystemExit(1)

probe = result.get("iris_template")
if probe is None:
    raise SystemExit("Не удалось получить шаблон")

if isinstance(probe, dict):
    probe = IrisTemplate.deserialize(probe)

matcher = iris.HammingDistanceMatcher(normalise=False)
matches = []

for row in rows:
    reference = IrisTemplate.deserialize(row[0])
    distance = float(matcher.run(probe, reference))

    if not math.isfinite(distance):
        raise SystemExit("Ошибка сравнения: поиск не завершён")

    matches.append((distance, row))

# Проверяем, сколько разных пользователей проходят порог.
accepted = {}
for distance, row in matches:
    user_id = row[4]
    if distance < THRESHOLD:
        if user_id not in accepted or distance < accepted[user_id][0]:
            accepted[user_id] = (distance, row)

print()

if not accepted:
    print("Пользователь не найден.")
elif len(accepted) > 1:
    print("Неоднозначное совпадение. Требуется повторная проверка.")
else:
    distance, row = next(iter(accepted.values()))

    print("ПОЛЬЗОВАТЕЛЬ НАЙДЕН")
    print("User ID:", row[4])
    print("Имя:", row[5])
    print("Email:", row[6])
    print("Телефон:", row[7])
    print("ID участника датасета:", row[3])
    print(f"Hamming distance: {distance:.6f}")