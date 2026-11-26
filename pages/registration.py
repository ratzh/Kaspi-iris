from importlib.util import find_spec
import math
import re

import streamlit as st

st.set_page_config(
    page_title="Регистрация | Kaspi Iris",
    page_icon="👁",
)

if find_spec("iris") is None:
    st.warning(
        "Регистрация через Open-IRIS доступна в основном приложении Kaspi Iris. "
        "Для поиска глаз и сохранения по сеансам вернитесь на страницу selfie_app."
    )
    st.code(".venv310/bin/python -m streamlit run app.py --server.port 8501", language="sh")
    st.stop()

import cv2
import iris
import numpy as np
import psycopg
from iris.io.dataclasses import IrisTemplate
from psycopg.types.json import Jsonb

THRESHOLD = 0.345085

st.title("Регистрация пользователя")

dataset = st.selectbox(
    "Источник снимка",
    ["CUST-Iris-V1", "Personal-RGB"],
)

if dataset == "Personal-RGB":
    st.info(
        "Загрузите фотографию ПРАВОГО глаза с согласия человека. "
        "Режим экспериментальный: модель рассчитана "
        "на инфракрасные снимки."
    )
else:
    st.caption("Учебный профиль и снимок глаза №1 из CUST-Iris.")

with st.sidebar:
    st.header("Подключение к базе")
    host = st.text_input("Host", value="localhost")
    port = st.number_input(
        "Port", value=5432, min_value=1, max_value=65535
    )
    database = st.text_input("Database", value="kaspi_db")
    username = st.text_input("Username", value="postgres")
    password = st.text_input("Пароль PostgreSQL", type="password")

with st.form("registration"):
    full_name = st.text_input("Имя и фамилия")
    email = st.text_input("Email")
    phone = st.text_input("Телефон")

    uploaded = st.file_uploader(
        "Регистрационный снимок",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    submitted = st.form_submit_button(
        "Зарегистрировать",
        type="primary",
    )

if not submitted:
    st.stop()

full_name = full_name.strip()
email = email.strip()
phone = phone.strip()

if not all([full_name, email, phone, uploaded]):
    st.warning("Заполните все поля и выберите снимок.")
    st.stop()

if len(full_name) > 100 or len(email) > 100 or len(phone) > 20:
    st.warning(
        "Максимум: имя — 100, email — 100, телефон — 20 символов."
    )
    st.stop()

if "@" not in email:
    st.warning("Проверьте email.")
    st.stop()

subject_id = None
eye_side = "R"

if dataset == "CUST-Iris-V1":
    match = re.fullmatch(
        r"(\d+)_1_(\d+)\.(jpg|jpeg|png|bmp)",
        uploaded.name,
        flags=re.IGNORECASE,
    )

    if match is None:
        st.warning(
            "Для CUST-Iris выберите оригинальный файл "
            "вида 115_1_1.jpg. Для своего фото выберите Personal-RGB."
        )
        st.stop()

    subject_id = int(match.group(1))

    # Анатомическая сторона глаза №1 пока не подтверждена.
    eye_side = None

image = cv2.imdecode(
    np.frombuffer(uploaded.getvalue(), dtype=np.uint8),
    cv2.IMREAD_GRAYSCALE,
)

if image is None:
    st.error("Не удалось прочитать изображение.")
    st.stop()

st.image(image, caption=uploaded.name, width=300)

try:
    with st.spinner("Создаём шаблон радужки..."):
        if "registration_pipeline" not in st.session_state:
            st.session_state.registration_pipeline = iris.IRISPipeline()

        result = st.session_state.registration_pipeline(
            iris.IRImage(
                img_data=image,
                image_id="registration_eye",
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
        st.warning("Недостаточная резкость. Выберите другой снимок.")
    else:
        st.warning("Снимок не прошёл обработку.")

    with st.expander("Причина"):
        st.text(error.get("message", str(error)))
    st.stop()

try:
    template = result.get("iris_template")
    if template is None:
        raise ValueError("Шаблон не получен")

    if isinstance(template, dict):
        probe = IrisTemplate.deserialize(template)
        serialized = template
    else:
        probe = template
        serialized = template.serialize()

except Exception as error:
    st.error("Не удалось подготовить шаблон.")
    with st.expander("Причина"):
        st.text(str(error))
    st.stop()

try:
    with st.spinner("Проверяем дубликаты и сохраняем..."):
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
                    "LOCK TABLE public.user_biometrics "
                    "IN SHARE ROW EXCLUSIVE MODE"
                )

                if subject_id is not None:
                    cur.execute(
                        """
                        SELECT u.full_name
                        FROM public.user_biometrics AS b
                        JOIN public.users AS u
                            ON u.user_id = b.user_id
                        WHERE b.source_dataset = %s
                          AND b.source_subject_id = %s
                          AND b.source_eye_index = 1
                        """,
                        (dataset, subject_id),
                    )
                    existing = cur.fetchone()

                    if existing:
                        st.warning(
                            f"Участник №{subject_id} уже "
                            f"зарегистрирован: {existing[0]}"
                        )
                        st.stop()

                cur.execute(
                    """
                    SELECT iris_template, encoder_version,
                           processing_eye_side
                    FROM public.user_biometrics
                    WHERE source_dataset = %s
                      AND source_eye_index = 1
                    """,
                    (dataset,),
                )

                matcher = iris.HammingDistanceMatcher(normalise=False)

                for data, version, side in cur.fetchall():
                    if version != iris.__version__ or side != "right":
                        raise ValueError(
                            "Версия или настройки эталонов отличаются"
                        )

                    reference = IrisTemplate.deserialize(data)
                    distance = float(matcher.run(probe, reference))

                    if not math.isfinite(distance):
                        raise ValueError("Некорректное сравнение")

                    if distance < THRESHOLD:
                        st.warning(
                            "Найден похожий зарегистрированный шаблон. "
                            "Новый профиль не создан. Проверьте снимок "
                            "на странице поиска."
                        )
                        st.stop()

                cur.execute(
                    """
                    INSERT INTO public.users (full_name, email, phone)
                    VALUES (%s, %s, %s)
                    RETURNING user_id
                    """,
                    (full_name, email, phone),
                )
                user_id = cur.fetchone()[0]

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
                    VALUES (%s, %s, %s, %s, %s, 1, %s, %s, %s)
                    """,
                    (
                        user_id,
                        eye_side,
                        Jsonb(serialized),
                        dataset,
                        subject_id,
                        uploaded.name,
                        iris.__version__,
                        "right",
                    ),
                )

except psycopg.errors.UniqueViolation as error:
    st.error(
        "Регистрация отменена: повторяется уникальное значение."
    )
    st.caption(f"Ограничение: {error.diag.constraint_name}")
    st.stop()

except psycopg.Error as error:
    st.error("Регистрация отменена из-за ошибки базы данных.")
    with st.expander("Причина"):
        st.text(error.diag.message_primary or "Ошибка подключения")
    st.stop()

except Exception as error:
    st.error(f"Регистрация отменена: {error}")
    st.stop()

st.success("Пользователь зарегистрирован!")

with st.container(border=True):
    st.subheader(full_name)
    st.write("**User ID:**", user_id)
    st.write("**Email:**", email)
    st.write("**Телефон:**", phone)
    st.write("**Источник:**", dataset)

st.info(
    "Теперь откройте страницу поиска, выберите тот же источник "
    "и загрузите ДРУГОЙ снимок этого же глаза."
)