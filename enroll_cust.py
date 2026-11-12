from pathlib import Path
from collections import defaultdict
from getpass import getpass
import re

import cv2
import iris
import psycopg
from psycopg.types.json import Jsonb

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "data/cust-iris/CUST-Iris/CUST-Iris-V1"
DATASET = "CUST-Iris-V1"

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
registered = eligible[10:50]

if len(registered) != 40:
    raise RuntimeError("Не найдены 40 участников")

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
            SELECT user_id, full_name
            FROM public.users
            ORDER BY user_id
            LIMIT 40
            """
        )
        users = cur.fetchall()

        if len(users) != 40:
            raise RuntimeError("В users должно быть минимум 40 профилей")

        print("Загружаем pipeline...", flush=True)
        pipeline = iris.IRISPipeline()
        added = 0

        for number, (person, user) in enumerate(
            zip(registered, users), start=1
        ):
            user_id, full_name = user

            cur.execute(
                """
                SELECT user_id
                FROM public.user_biometrics
                WHERE source_dataset = %s
                  AND source_subject_id = %s
                  AND source_eye_index = %s
                """,
                (DATASET, person, 1),
            )
            existing = cur.fetchone()

            if existing is not None:
                if existing[0] != user_id:
                    raise RuntimeError(
                        f"Участник {person} уже связан с другим user_id"
                    )
                print(f"[{number}/40] ID {person} уже сохранён")
                continue

            _, path = sorted(groups[person])[0]
            print(
                f"[{number}/40] {path.name} → {full_name}",
                flush=True,
            )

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

            if hasattr(template, "serialize"):
                template = template.serialize()

            cur.execute(
                """
                INSERT INTO public.user_biometrics (
                    user_id,
                    eye_side,
                    iris_template,
                    source_dataset,
                    source_subject_id,
                    source_eye_index,
                    source_image_path,
                    encoder_version,
                    processing_eye_side
                )
                VALUES (%s, NULL, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    user_id,
                    Jsonb(template),
                    DATASET,
                    person,
                    1,
                    path.relative_to(BASE).as_posix(),
                    iris.__version__,
                    "right",
                ),
            )
            added += 1

        cur.execute(
            """
            SELECT COUNT(*)
            FROM public.user_biometrics
            WHERE source_dataset = %s
            """,
            (DATASET,),
        )
        total = cur.fetchone()[0]

        if total != 40:
            raise RuntimeError(f"Ожидалось 40 эталонов, получено {total}")

print("Запись завершена.")
print("Добавлено новых шаблонов:", added)
print("Эталонов CUST-Iris в БД:", total)
