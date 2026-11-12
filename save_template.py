import json
from pathlib import Path
from getpass import getpass

import psycopg
from psycopg.types.json import Jsonb

path = Path(__file__).resolve().parent / "output" / "iris_template.json"
with path.open(encoding="utf-8") as file:
    template = json.load(file)

user_id = int(input("ID учебного пользователя: "))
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
            "SELECT full_name FROM public.users WHERE user_id = %s",
            (user_id,),
        )
        user = cur.fetchone()
        if user is None:
            raise ValueError("Пользователь с таким ID не найден")

        # Не добавляем повторно тот же шаблон этому пользователю.
        cur.execute(
            """
            SELECT biometric_id
            FROM public.user_biometrics
            WHERE user_id = %s
              AND eye_side = %s
              AND iris_template = %s
            """,
            (user_id, "R", Jsonb(template)),
        )
        existing = cur.fetchone()

        if existing:
            biometric_id = existing[0]
            print("Такая запись уже существует.")
        else:
            cur.execute(
                """
                INSERT INTO public.user_biometrics
                    (user_id, eye_side, iris_template)
                VALUES (%s, %s, %s)
                RETURNING biometric_id
                """,
                (user_id, "R", Jsonb(template)),
            )
            biometric_id = cur.fetchone()[0]

        cur.execute(
            """
            SELECT iris_template
            FROM public.user_biometrics
            WHERE biometric_id = %s
            """,
            (biometric_id,),
        )
        if cur.fetchone()[0] != template:
            raise RuntimeError("Сохранённый шаблон отличается от файла")

print("Сохранение и проверка завершены.")
print("Учебный пользователь:", user[0])
print("biometric_id:", biometric_id)