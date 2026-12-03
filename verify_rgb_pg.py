"""Register and compare RGB iris templates in PostgreSQL."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


BASE = Path(__file__).resolve().parent
MODEL = BASE / "models/vis_irisformer"
CHECKPOINT = MODEL / "sota.pth"
FORMAT = "vis-irisformer-map-rope2d-f32le-v1"
TEMPLATE_SHAPE = (128, 768)
DEMO_THRESHOLD = 0.8382


def encode_worker(directory):
    import numpy as np
    from torch.nn.functional import normalize

    from evaluate_vis_rgb import encode_strips

    features = encode_strips(sorted(directory.glob("*.png")), MODEL / "source", CHECKPOINT)
    for name, tensor in features.items():
        unit = normalize(tensor[0], dim=-1).cpu().numpy().astype("<f4")
        np.save(directory / f"{name}.npy", unit, allow_pickle=False)


def encode_samples(folders):
    import iris
    import numpy as np

    from demo_rgb import prepare

    pipeline = iris.IRISPipeline()
    encoded = {}
    sides = set()
    with TemporaryDirectory(prefix="kaspi-rgb-verify-") as temp:
        directory = Path(temp)
        (directory / "crops").mkdir()
        for folder in folders:
            row, template = prepare(folder, pipeline, directory)
            sides.add(row["side"])
            if template is None:
                print(f"Кадр отклонён: {folder.name[:8]} ({row['error']})", flush=True)
            else:
                print(folder.name[:8], row["method"], "OK", flush=True)
            if template is not None:
                encoded[folder.name] = row["method"]
        if len(sides) != 1:
            raise ValueError("Выберите снимки одного и того же глаза.")
        if not encoded:
            raise ValueError("Ни один снимок не дал пригодный шаблон.")
        subprocess.run([
            os.environ.get("KASPI_ENCODER_PYTHON", str(BASE / ".venv-selfie/bin/python")), __file__,
            "_encode", str(directory),
        ], check=True)
        features = {}
        for sample in encoded:
            feature = np.load(directory / f"{sample}.npy", allow_pickle=False)
            if feature.shape != TEMPLATE_SHAPE or not np.isfinite(feature).all():
                raise ValueError(f"Некорректный шаблон: {sample}")
            features[sample] = feature
    return sides.pop(), features


def checkpoint_digest():
    digest = hashlib.sha256()
    with CHECKPOINT.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    import numpy as np
    import psycopg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enroll", "verify"))
    parser.add_argument("--person", type=int, required=True, help="номер заявленного участника")
    parser.add_argument("--name", help="имя нового профиля при записи эталонов")
    parser.add_argument("--reference-session", type=int, metavar="N",
                        help="использовать эталоны только этого сеанса")
    parser.add_argument("--demo-decision", action="store_true", help="демо-порог для профиля №1, сеанс 4")
    parser.add_argument("--db", default="kaspi_db")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_intermixed_args()
    if not 1 <= args.person <= 9999:
        parser.error("Номер участника должен быть между 1 и 9999.")
    if args.demo_decision and (args.action, args.person, args.reference_session) != ("verify", 1, 4):
        parser.error("Демо-порог доступен для проверки профиля №1 по эталону сеанса 4.")
    participant = f"person_{args.person:04d}"
    reference_ids = None
    if args.reference_session is not None:
        if args.action != "verify" or not 1 <= args.reference_session <= 9999:
            parser.error("--reference-session задаёт номер сеанса (1–9999) для сравнения.")
        session = BASE / "data/single_eye_rgb/samples" / participant / f"session_{args.reference_session:02d}"
        reference_ids = [path.parent.name for path in session.glob("*/metadata.json")]
        if not reference_ids:
            parser.error(f"У {participant} нет кадров сеанса {args.reference_session}.")
    name = args.name.strip() if args.name else None
    if args.name is not None and (args.action != "enroll" or not name or len(name) > 100):
        parser.error("--name задаёт имя длиной 1–100 символов при записи эталонов.")
    folders = list(dict.fromkeys(path.resolve() for path in args.folders))
    if args.action == "enroll":
        for folder in folders:
            metadata = json.loads((folder / "metadata.json").read_text())
            if metadata["person_id"] != participant:
                parser.error(f"Кадр {folder.name} принадлежит другому участнику.")
    side, features = encode_samples(folders)
    digest = checkpoint_digest()

    with psycopg.connect(dbname=args.db, connect_timeout=5) as conn:
        if args.action == "enroll":
            conn.execute((BASE / "schema_rgb.sql").read_text())
            if name is not None:
                conn.execute("""
                    INSERT INTO public.rgb_iris_profiles (participant, full_name)
                    VALUES (%s, %s) ON CONFLICT (participant) DO NOTHING
                """, (participant, name))
                saved_name = conn.execute("""
                    SELECT full_name FROM public.rgb_iris_profiles WHERE participant = %s
                """, (participant,)).fetchone()[0]
                if saved_name != name:
                    raise ValueError(f"Номер уже связан с профилем {saved_name}.")
            with conn.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO public.rgb_iris_references
                        (participant, eye_side, sample_id, encoder_format, checkpoint_sha256, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, [
                    (participant, side, sample, FORMAT, digest, feature.tobytes())
                    for sample, feature in features.items()
                ])
                print("Новых эталонов:", cursor.rowcount)
            return

        profile = conn.execute("""
            SELECT full_name FROM public.rgb_iris_profiles WHERE participant = %s
        """, (participant,)).fetchone()
        if profile and reference_ids is None:
            parser.error("Для именного профиля укажи сеанс эталонов через --reference-session.")
        references = conn.execute("""
            SELECT r.sample_id, r.embedding, p.full_name
            FROM public.rgb_iris_references AS r
            LEFT JOIN public.rgb_iris_profiles AS p USING (participant)
            WHERE r.participant = %s AND r.eye_side = %s AND r.encoder_format = %s AND r.checkpoint_sha256 = %s
              AND (%s::text[] IS NULL OR r.sample_id = ANY(%s::text[]))
        """, (participant, side, FORMAT, digest, reference_ids, reference_ids)).fetchall()
    if not references:
        raise SystemExit(f"У {participant} нет зарегистрированных шаблонов этого глаза.")
    display_name = references[0][2] or participant
    if args.demo_decision and side != "left":
        parser.error("Демо-порог рассчитан для левого глаза.")
    print(f"Заявленный профиль: {display_name}")
    if args.demo_decision:
        print(f"Демо-порог: {DEMO_THRESHOLD * 100:.2f} из 100")
    scores = []
    for sample, feature in features.items():
        candidates = []
        for reference_id, raw, _ in references:
            if reference_id == sample:
                continue
            reference = np.frombuffer(raw, dtype="<f4").reshape(TEMPLATE_SHAPE)
            candidates.append(float((reference * feature).sum(axis=-1).mean()))
        if candidates:
            score = max(candidates)
            scores.append(score)
            line = f"{sample[:8]} → {display_name}: {score * 100:.2f} из 100"
            if args.demo_decision:
                line += " · Совпадение (демо)" if score >= DEMO_THRESHOLD else " · Отказ (демо)"
            print(line)
        else:
            print(f"{sample[:8]}: этот же кадр уже в эталонах, сравнение пропущено")
    if scores:
        print(f"Среднее сходство: {np.mean(scores) * 100:.2f} из 100 ({len(scores)} кадров)")
    else:
        raise SystemExit("Нет независимых кадров для сравнения.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_encode":
        encode_worker(Path(sys.argv[2]))
    else:
        main()
