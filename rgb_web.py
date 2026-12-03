"""PostgreSQL registration and matching for the local RGB camera demo."""
import argparse
import hashlib
import hmac
import json
import os
import secrets
import sys
from pathlib import Path

import numpy as np
import psycopg

from verify_rgb_pg import BASE, FORMAT, TEMPLATE_SHAPE, checkpoint_digest, encode_samples


THRESHOLD = 0.80


def password_digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)


def password_login(person, password, database):
    with psycopg.connect(dbname=database, connect_timeout=5) as conn:
        row = conn.execute("""
            SELECT full_name, password_salt, password_hash FROM public.rgb_iris_profiles
            WHERE participant = %s
        """, (person,)).fetchone()
    name, salt, expected = row if row else (None, None, None)
    digest = password_digest(password, salt or bytes(16))
    if expected is None or not hmac.compare_digest(digest, expected):
        return {"status": "denied"}
    return {"status": "approved", "name": name, "number": int(person.rsplit("_", 1)[1])}


def run(action, folder, name, person, database, password):
    if action == "password":
        return password_login(person, password, database)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    side, features = encode_samples([folder])
    feature = features[metadata["sample_id"]]
    digest = checkpoint_digest()

    with psycopg.connect(dbname=database, connect_timeout=5) as conn:
        if action == "register":
            conn.execute((BASE / "schema_rgb.sql").read_text())
            salt = secrets.token_bytes(16)
            digest_password = password_digest(password, salt)
            if not conn.execute("""
                INSERT INTO public.rgb_iris_profiles (participant, full_name, password_salt, password_hash)
                VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING participant
            """, (person, name, salt, digest_password)).fetchone():
                raise ValueError("Номер уже зарегистрирован. Для проверки выберите «Вход по глазу».")
            conn.execute("""
                INSERT INTO public.rgb_iris_references
                    (participant, eye_side, sample_id, encoder_format, checkpoint_sha256, embedding, web_enabled)
                VALUES (%s, %s, %s, %s, %s, %s, true)
            """, (person, side, metadata["sample_id"], FORMAT, digest, feature.tobytes()))
            return {"status": "registered", "name": name, "number": int(person.rsplit("_", 1)[1])}

        references = conn.execute("""
            SELECT r.participant, p.full_name, r.embedding
            FROM public.rgb_iris_references AS r
            JOIN public.rgb_iris_profiles AS p USING (participant)
            WHERE r.eye_side = %s AND r.encoder_format = %s AND r.checkpoint_sha256 = %s
                AND r.web_enabled AND (%s::text IS NULL OR r.participant = %s)
        """, (side, FORMAT, digest, person, person)).fetchall()

    candidates = {}
    for participant, full_name, raw in references:
        reference = np.frombuffer(raw, dtype="<f4").reshape(TEMPLATE_SHAPE)
        score = float((reference * feature).sum(axis=-1).mean())
        if np.isfinite(score) and (participant not in candidates or score > candidates[participant][0]):
            candidates[participant] = (score, full_name)
    if not candidates:
        return {"status": "no_reference", "profiles_checked": 0}

    ranking = sorted(candidates.items(), key=lambda item: item[1][0], reverse=True)
    best, (score, full_name) = ranking[0]
    result = {"score": score, "threshold": THRESHOLD, "profiles_checked": len(ranking)}
    if score <= THRESHOLD:
        return {**result, "status": "denied"}
    if len(ranking) > 1 and score == ranking[1][1][0]:
        return {**result, "status": "ambiguous"}
    return {**result, "status": "approved", "name": full_name, "number": int(best.rsplit("_", 1)[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "login", "password"))
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--name")
    parser.add_argument("--person")
    parser.add_argument("--db", default=os.environ.get("PGDATABASE", "kaspi_db"))
    args = parser.parse_args()
    try:
        secret = sys.stdin.read() if args.action in {"register", "password"} else ""
        result = run(args.action, args.folder, args.name, args.person, args.db, secret)
    except ValueError as error:
        result = {"status": "rejected", "error": str(error)}
    except psycopg.Error as error:
        print(f"PostgreSQL: {type(error).__name__}", file=sys.stderr)
        result = {"status": "error", "error": "Не удалось выполнить операцию в PostgreSQL."}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
