import json
import math
from pathlib import Path
from getpass import getpass

import iris
import psycopg
from iris.io.dataclasses import IrisTemplate

path = Path(__file__).resolve().parent / "output" / "iris_template.json"
with path.open(encoding="utf-8") as file:
    file_data = json.load(file)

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
            SELECT b.iris_template, u.full_name
            FROM public.user_biometrics AS b
            JOIN public.users AS u ON u.user_id = b.user_id
            WHERE b.biometric_id = %s
            """,
            (1,),
        )
        row = cur.fetchone()

if row is None:
    raise ValueError("Шаблон с biometric_id = 1 не найден")

db_data, full_name = row

file_template = IrisTemplate.deserialize(file_data)
db_template = IrisTemplate.deserialize(db_data)

# Для технической проверки используем обычную Hamming distance.
matcher = iris.HammingDistanceMatcher(normalise=False)
distance = float(matcher.run(file_template, db_template))

if not math.isfinite(distance):
    raise RuntimeError("Matcher не смог вычислить корректное расстояние")

print("Учебный профиль:", full_name)
print("JSON из файла совпадает с БД:", file_data == db_data)
print(f"Hamming distance: {distance:.6f}")

if abs(distance) < 1e-9:
    print("Проверка пройдена: восстановленные шаблоны совпадают.")
else:
    print("Расстояние не равно нулю — нужно проверить данные.")

    