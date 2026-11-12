from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import os
import shutil
import tempfile

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


register_heif_opener()

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "face_landmarker.task"
DATASET = BASE / "data" / "selfie_rgb" / "samples"

EYE_GROUPS = [
    [
        33, 133, 160, 159, 158, 157, 173,
        144, 145, 153, 154, 155, 246, 161, 163, 7,
    ],
    [
        362, 263, 387, 386, 385, 384, 398,
        373, 374, 380, 381, 382, 466, 388, 390, 249,
    ],
]


def calculate_sharpness(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def png_bytes(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def extract_eyes(image, landmarks):
    height, width = image.shape[:2]

    points = np.array([
        (point.x * width, point.y * height)
        for point in landmarks
    ])

    groups = sorted(
        EYE_GROUPS,
        key=lambda ids: float(points[ids, 0].mean()),
    )

    records = []

    for index, indices in enumerate(groups):
        eye_points = points[indices]
        xmin, ymin = eye_points.min(axis=0)
        xmax, ymax = eye_points.max(axis=0)

        eye_width = max(float(xmax - xmin), 1.0)
        cx = float((xmin + xmax) / 2)
        cy = float((ymin + ymax) / 2)

        half_width = eye_width * 0.8
        half_height = max(
            eye_width * 0.45,
            float(ymax - ymin) * 0.9,
        )

        x1 = max(0, int(np.floor(cx - half_width)))
        y1 = max(0, int(np.floor(cy - half_height)))
        x2 = min(width, int(np.ceil(cx + half_width)))
        y2 = min(height, int(np.ceil(cy + half_height)))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Получена пустая область глаза.")

        crop = image[y1:y2, x1:x2].copy()
        position = "image_left" if index == 0 else "image_right"

        records.append({
            "crop": crop,
            "file": f"{position}.png",
            "position_on_image": position,
            "bbox_xyxy": [x1, y1, x2, y2],
            "width": int(crop.shape[1]),
            "height": int(crop.shape[0]),
            "laplacian_variance": calculate_sharpness(crop),
        })

    return records


st.set_page_config(
    page_title="Kaspi Iris — Selfie",
    page_icon="📷",
    layout="wide",
)

st.title("Kaspi Iris — подготовка снимков глаз")
st.caption(
    "Автоматическое выделение глаз и сбор данных "
    "для разметки и обучения модели радужки."
)

st.info(
    "На этой странице мы готовим данные. "
    "Модель распознавания радужки пока не обучается, "
    "личность человека не определяется."
)

uploaded = st.file_uploader(
    "Загрузите целое селфи с одним лицом",
    type=["jpg", "jpeg", "png", "heic", "heif"],
)

if uploaded is None:
    st.stop()

source_bytes = uploaded.getvalue()
source_hash = hashlib.sha256(source_bytes).hexdigest()

try:
    with Image.open(BytesIO(source_bytes)) as photo:
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        image = np.array(photo)

except Exception as error:
    st.error("Не удалось открыть фотографию.")
    st.text(str(error))
    st.stop()

height, width = image.shape[:2]
st.caption(f"Исходное изображение: {width} × {height} пикселей")

if not MODEL.is_file():
    st.error(f"Не найден файл модели: {MODEL}")
    st.stop()

# Результаты сохраняются между нажатиями кнопок.
if st.button("Найти глаза", type="primary"):
    st.session_state.pop("selfie_result", None)

    try:
        with st.spinner("Находим лицо и области глаз..."):
            if "selfie_detector" not in st.session_state:
                options = vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(
                        model_asset_path=str(MODEL)
                    ),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=2,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                )

                st.session_state.selfie_detector = (
                    vision.FaceLandmarker.create_from_options(options)
                )

            # Уменьшаем только копию для поиска.
            # Глаза вырезаем из оригинальных пикселей.
            scale = min(1.0, 1600 / max(height, width))

            detection_image = cv2.resize(
                image,
                (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(detection_image),
            )

            result = st.session_state.selfie_detector.detect(mp_image)

            if not result.face_landmarks:
                st.warning(
                    "Лицо не найдено. Загрузите селфи "
                    "с полностью видимым лицом."
                )

            elif len(result.face_landmarks) != 1:
                st.warning(
                    "В кадре несколько лиц. "
                    "Используйте фото одного человека."
                )

            else:
                eyes = extract_eyes(
                    image,
                    result.face_landmarks[0],
                )

                st.session_state.selfie_result = {
                    "source_hash": source_hash,
                    "eyes": eyes,
                    "model_sha256": hashlib.sha256(
                        MODEL.read_bytes()
                    ).hexdigest(),
                }

    except Exception as error:
        st.error("Не удалось выделить глаза.")
        st.text(str(error))

prepared = st.session_state.get("selfie_result")

# Не показываем результаты от предыдущего загруженного фото.
if prepared is None or prepared["source_hash"] != source_hash:
    st.caption("Нажмите «Найти глаза», чтобы обработать это селфи.")
    st.stop()

eyes = prepared["eyes"]
annotated = image.copy()

for eye in eyes:
    x1, y1, x2, y2 = eye["bbox_xyxy"]

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2 - 1, y2 - 1),
        (0, 220, 100),
        max(2, round(width / 500)),
    )

st.success("Найдено одно лицо и выделены две области глаз.")

st.image(
    annotated,
    caption="Области глаз на исходном селфи",
    use_container_width=True,
)

columns = st.columns(2)

for index, (column, eye) in enumerate(zip(columns, eyes)):
    with column:
        position = "слева" if index == 0 else "справа"

        st.subheader(f"Глаз {position} на изображении")
        st.image(eye["crop"], use_container_width=True)

        st.write(
            f"Фрагмент из оригинала: "
            f"{eye['width']} × {eye['height']} пикселей"
        )

        with st.expander("Технические показатели"):
            st.write(
                "Laplacian variance: "
                f"{eye['laplacian_variance']:.2f}"
            )
            st.caption(
                "Показатель резкости всего фрагмента. "
                "Он не подтверждает качество текстуры радужки "
                "и не равен оценке Open-IRIS."
            )

        st.download_button(
            "Скачать фрагмент",
            data=png_bytes(eye["crop"]),
            file_name=eye["file"],
            mime="image/png",
            key=f"download_{index}",
        )

st.caption(
    "Слева и справа указаны относительно изображения. "
    "Анатомическую сторону глаза нужно проверить вручную."
)

st.divider()
st.subheader("Сохранение для обучения")

with st.form("save_dataset_form"):
    col1, col2 = st.columns(2)

    with col1:
        person_number = st.number_input(
            "Номер участника",
            min_value=1,
            max_value=9999,
            value=1,
            step=1,
        )

    with col2:
        session_number = st.number_input(
            "Номер сеанса",
            min_value=1,
            max_value=9999,
            value=1,
            step=1,
        )

    st.caption(
        "Для одного человека сохраняйте постоянный номер. "
        "При съёмке в другой день создавайте новый сеанс."
    )

    mirror_status = st.selectbox(
        "Исходное селфи зеркальное?",
        ["Не знаю", "Нет", "Да"],
    )

    left_crop_side = st.selectbox(
        "Глаз слева НА ИЗОБРАЖЕНИИ — какой глаз человека?",
        ["Не определено", "Правый", "Левый"],
        help="Если не уверены, оставьте «Не определено».",
    )

    reflection_level = st.selectbox(
        "Отражения — предварительная ручная оценка",
        ["Не оценено", "Нет или слабые", "Заметные", "Сильные"],
    )

    notes = st.text_input(
        "Условия съёмки",
        placeholder="Например: возле окна, фронтальная камера",
    )

    consent = st.checkbox(
        "Участник согласен на использование снимков "
        "в этом учебном проекте"
    )

    save_clicked = st.form_submit_button(
        "Сохранить в набор данных",
        type="primary",
    )

if save_clicked:
    if not consent:
        st.warning("Для сохранения нужно согласие участника.")

    else:
        person_id = f"person_{int(person_number):04d}"
        session_id = f"session_{int(session_number):02d}"

        digest = hashlib.sha256()
        digest.update(f"{width}x{height}:RGB".encode("utf-8"))
        digest.update(image.tobytes())
        sample_id = digest.hexdigest()

        parent = DATASET / person_id / session_id
        destination = parent / sample_id

        # Ищем повтор того же изображения во всём наборе,
        # чтобы оно случайно не попало к другому участнику.
        duplicates = list(
            DATASET.glob(f"person_*/session_*/{sample_id}")
        ) if DATASET.exists() else []

        if duplicates:
            st.warning(
                "Это изображение уже есть в наборе. "
                "Повторная запись не создана."
            )
            st.code(str(duplicates[0]), language=None)

        else:
            temporary = None

            try:
                parent.mkdir(parents=True, exist_ok=True)
                temporary = Path(
                    tempfile.mkdtemp(prefix=".saving_", dir=parent)
                )

                # Сохраняем ориентированные RGB-пиксели в PNG.
                # EXIF и GPS исходного файла не переносятся.
                Image.fromarray(image).save(
                    temporary / "selfie.png",
                    format="PNG",
                )

                if left_crop_side == "Правый":
                    sides = ["right", "left"]
                elif left_crop_side == "Левый":
                    sides = ["left", "right"]
                else:
                    sides = ["unknown", "unknown"]

                eye_metadata = []

                for index, eye in enumerate(eyes):
                    Image.fromarray(eye["crop"]).save(
                        temporary / eye["file"],
                        format="PNG",
                    )

                    record = {
                        key: value
                        for key, value in eye.items()
                        if key != "crop"
                    }

                    record["anatomical_side_manual"] = sides[index]
                    record["annotation_status"] = "not_annotated"
                    eye_metadata.append(record)

                metadata = {
                    "schema_version": 1,
                    "person_id": person_id,
                    "session_id": session_id,
                    "sample_id": sample_id,
                    "created_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "source_filename": uploaded.name,
                    "source_file_sha256": source_hash,
                    "selfie_file": "selfie.png",
                    "selfie_width": width,
                    "selfie_height": height,
                    "mirror_status_manual": mirror_status,
                    "reflection_level_manual": reflection_level,
                    "notes": notes,
                    "consent_confirmed": True,
                    "mediapipe_version": mp.__version__,
                    "detector_model_sha256": (
                        prepared["model_sha256"]
                    ),
                    "crop_method": "landmark_bbox_v1",
                    "eyes": eye_metadata,
                }

                (temporary / "metadata.json").write_text(
                    json.dumps(
                        metadata,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                # Готовая папка появляется после успешной
                # записи всех четырёх файлов.
                os.rename(temporary, destination)
                temporary = None

                st.success("Селфи и оба глаза сохранены.")
                st.code(str(destination), language=None)

            except Exception as error:
                st.error("Не удалось сохранить снимок.")
                st.text(str(error))

            finally:
                if temporary is not None:
                    shutil.rmtree(temporary, ignore_errors=True)

st.info(
    "Следующий этап — ручная разметка радужки, зрачка "
    "и непригодных участков, включая блики. "
    "Сохранение фотографий само по себе не обучает модель."
)
