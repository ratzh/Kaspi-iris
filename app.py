import math

import cv2
import iris
import numpy as np
import psycopg
import streamlit as st
from iris.io.dataclasses import IrisTemplate

from pathlib import Path

LOGO = Path(__file__).resolve().parent / "assets" / "kaspi_logo.png"

THRESHOLD = 0.345085

st.set_page_config(
    page_title="Kaspi Iris",
    page_icon=str(LOGO) if LOGO.is_file() else "👁",
    layout="wide",
)

logo_col, title_col = st.columns([1, 8])

with logo_col:
    if LOGO.is_file():
        st.image(str(LOGO), width=75)

with title_col:
    st.title("Kaspi Iris")

st.caption("Поиск пользователя по радужке глаза")

dataset = st.selectbox(
    "Источник снимка",
    ["CUST-Iris-V1", "Personal-RGB"],
)

if dataset == "Personal-RGB":
    st.info(
        "Загрузите фотографию ПРАВОГО глаза. "
        "Работа на фото телефона и порог сравнения "
        "пока не прошли отдельную проверку."
    )
else:
    st.caption("Используем глаз №1 из CUST-Iris и учебные профили.")

with st.sidebar:
    st.header("Подключение к базе")
    host = st.text_input("Host", value="localhost")
    port = st.number_input(
        "Port", value=5432, min_value=1, max_value=65535
    )
    database = st.text_input("Database", value="kaspi_db")
    username = st.text_input("Username", value="postgres")
    password = st.text_input("Пароль PostgreSQL", type="password")

uploaded = st.file_uploader(
    "Загрузите снимок глаза",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded is None:
    st.info("Выберите изображение, затем нажмите «Проверить».")
    st.stop()

image = cv2.imdecode(
    np.frombuffer(uploaded.getvalue(), dtype=np.uint8),
    cv2.IMREAD_GRAYSCALE,
)

if image is None:
    st.error("Не удалось прочитать изображение.")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("Снимок для проверки")
    st.image(image, caption=uploaded.name, width=350)

with right:
    st.subheader("Результат")

    if not st.button("Проверить", type="primary"):
        st.stop()

    try:
        with st.spinner("Читаем эталоны из PostgreSQL..."):
            with psycopg.connect(
                host=host,
                port=int(port),
                dbname=database,
                user=username,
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
                            u.user_id,
                            u.full_name,
                            u.email,
                            u.phone
                        FROM public.user_biometrics AS b
                        JOIN public.users AS u
                            ON u.user_id = b.user_id
                        WHERE b.source_dataset = %s
                          AND b.source_eye_index = 1
                        """,
                        (dataset,),
                    )
                    rows = cur.fetchall()

    except psycopg.Error:
        st.error(
            "Не удалось прочитать базу. Проверьте пароль "
            "и параметры подключения."
        )
        st.stop()

    if not rows:
        st.warning(
            "В выбранной группе пока нет зарегистрированных глаз. "
            "Сначала откройте страницу регистрации."
        )
        st.stop()

    if any(
        row[1] != iris.__version__ or row[2] != "right"
        for row in rows
    ):
        st.error("Версия или настройки эталонов отличаются.")
        st.stop()

    try:
        with st.spinner("Обрабатываем радужку..."):
            if "iris_pipeline" not in st.session_state:
                st.session_state.iris_pipeline = iris.IRISPipeline()

            result = st.session_state.iris_pipeline(
                iris.IRImage(
                    img_data=image,
                    image_id="uploaded_eye",
                    eye_side="right",
                )
            )

    except Exception as error:
        st.error("Не удалось запустить обработку.")
        with st.expander("Причина"):
            st.text(str(error))
        st.stop()

    error = result.get("error")

    if error is not None:
        if error.get("error_type") == "SharpnessEstimationError":
            st.warning("Недостаточная резкость. Повторите съёмку.")
        else:
            st.warning(
                "Снимок не прошёл обработку. "
                "Попробуйте другое изображение."
            )

        with st.expander("Причина"):
            st.text(error.get("message", str(error)))
        st.stop()

    try:
        probe = result.get("iris_template")
        if probe is None:
            raise ValueError("Шаблон не получен")

        if isinstance(probe, dict):
            probe = IrisTemplate.deserialize(probe)

        with st.spinner("Сравниваем с зарегистрированными глазами..."):
            matcher = iris.HammingDistanceMatcher(normalise=False)
            accepted = {}
            best_distance = float("inf")

            for row in rows:
                reference = IrisTemplate.deserialize(row[0])
                distance = float(matcher.run(probe, reference))

                if not math.isfinite(distance):
                    raise ValueError("Некорректное расстояние")

                best_distance = min(best_distance, distance)
                user_id = row[3]

                if distance < THRESHOLD:
                    previous = accepted.get(user_id)
                    if previous is None or distance < previous[0]:
                        accepted[user_id] = (distance, row)

    except Exception as error:
        st.error("Не удалось завершить сравнение.")
        with st.expander("Причина"):
            st.text(str(error))
        st.stop()

    if not accepted:
        st.error("Пользователь не найден")
        st.write("Подходящего совпадения в выбранной группе нет.")

    elif len(accepted) > 1:
        st.warning(
            "Неоднозначное совпадение. "
            "Требуется повторная проверка."
        )

    else:
        distance, row = next(iter(accepted.values()))
        st.success("Пользователь найден")

        with st.container(border=True):
            st.subheader(row[4])
            st.write("**User ID:**", row[3])
            st.write("**Email:**", row[5])
            st.write("**Телефон:**", row[6])

    with st.expander("Детали сравнения"):
        st.write(f"Минимальная Hamming distance: {best_distance:.6f}")
        st.write(f"Порог: {THRESHOLD}")
        st.write(f"Эталонов проверено: {len(rows)}")
        if dataset == "Personal-RGB":
            st.caption(
                "Порог подобран на CUST-Iris. "
                "Результат на фото телефона предварительный."
            )