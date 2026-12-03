"""Local demonstration of claimed-profile verification for captured iPhone frames."""
import json
import os
import subprocess
from pathlib import Path

import streamlit as st


BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/single_eye_rgb/samples"

st.set_page_config(page_title="Проверка глаза с iPhone")
st.title("Проверка глаза с iPhone")
st.caption("Сравнение с эталонами заявленного участника в PostgreSQL. Балл сходства отображается по шкале до 100.")

with st.sidebar:
    host = st.text_input("Host", "localhost")
    port = st.number_input("Port", value=5432, min_value=1, max_value=65535)
    database = st.text_input("Database", "kaspi_db")
    username = st.text_input("Username", "postgres")
    password = st.text_input("Пароль PostgreSQL", type="password")

action = st.radio("Действие", ("Записать эталоны", "Сравнить с эталонами"), horizontal=True)
claimed = st.number_input("Номер заявленного участника", value=1, min_value=1, max_value=9999)
registered = action == "Записать эталоны"
name = st.text_input("Имя нового профиля", max_chars=100) if registered else ""

capture_people = sorted(path.name for path in DATA.glob("person_*") if path.is_dir())
if not capture_people:
    st.warning("Нет сохранённых кадров iPhone.")
    st.stop()

if registered:
    capture_person = f"person_{int(claimed):04d}"
else:
    capture_person = st.selectbox("Из чьей папки взять проверочный кадр", capture_people)
    reference_sessions = sorted(
        path.name for path in (DATA / f"person_{int(claimed):04d}").glob("session_*") if path.is_dir()
    )
    reference_session = st.selectbox("Сеанс эталонов", reference_sessions, index=None,
                                    placeholder="Выбери сеанс регистрации")

sessions = sorted(path.name for path in (DATA / capture_person).glob("session_*") if path.is_dir())
if not sessions:
    st.info("Для выбранного участника пока нет сеансов.")
    st.stop()

session = st.selectbox("Сеанс снимков", sessions)
side = st.radio("Сторона глаза", ("left", "right"), format_func={"left": "Левый", "right": "Правый"}.get, horizontal=True)
demo_decision = False
if not registered and claimed == 1 and reference_session == "session_04" and side == "left":
    demo_decision = st.checkbox("Показать решение по демонстрационному порогу", value=True)
folders = []
for path in sorted((DATA / capture_person / session).glob("*/metadata.json")):
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata["anatomical_eye_side"] == side:
        folders.append(path.parent)

selected = st.multiselect(
    "Кадры", folders, default=folders[:3], format_func=lambda path: path.name[:8],
)
if st.button(action, type="primary", disabled=not selected or (not registered and not reference_session)):
    env = {
        **os.environ, "PGHOST": host, "PGPORT": str(port), "PGUSER": username,
    }
    if password:
        env["PGPASSWORD"] = password
    command = [
        str(BASE / ".venv310/bin/python"), str(BASE / "verify_rgb_pg.py"),
        "enroll" if registered else "verify", "--person", str(int(claimed)), "--db", database,
        *map(str, selected),
    ]
    if name.strip():
        command.extend(("--name", name.strip()))
    if not registered:
        command.extend(("--reference-session", reference_session.removeprefix("session_")))
    if demo_decision:
        command.append("--demo-decision")
    with st.spinner("Строим и сравниваем шаблоны…"):
        try:
            result = subprocess.run(command, cwd=BASE, env=env, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            st.error("Обработка заняла больше двух минут.")
            st.stop()
    if result.returncode:
        st.error("Операция завершилась ошибкой.")
        st.code(result.stderr or result.stdout, language=None)
    else:
        for line in result.stdout.splitlines():
            if line.startswith(("Новых эталонов", "Среднее сходство")):
                st.success(line)
            elif line.startswith("Заявленный профиль:"):
                st.subheader(line)
            elif line.startswith("Кадр отклонён:"):
                st.warning(line)
            elif line.startswith("Демо-порог:"):
                st.caption(line)
            elif " → " in line:
                st.write(line)
