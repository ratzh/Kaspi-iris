import argparse
import json
import os
import re
import ssl
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from PIL import Image


BASE = Path(__file__).resolve().parent
DATASET = BASE / "data" / "single_eye_rgb" / "samples"
PAGE = BASE / "eye_capture" / "index.html"
MAX_BYTES = 32 * 1024 * 1024


def save_frame(frame, fields):
    person, session, side, mirrored, scale = (
        fields[key][0] for key in ("person", "session", "side", "mirrored", "scale")
    )
    if not all(re.fullmatch(r"[1-9][0-9]{0,3}", value) for value in (person, session)):
        raise ValueError("Укажите номер участника и сеанса от 1 до 9999.")
    if side not in {"left", "right"} or mirrored not in {"true", "false"}:
        raise ValueError("Проверьте сторону глаза и режим предпросмотра.")
    scale = int(scale)
    if not 15 <= scale <= 95:
        raise ValueError("Масштаб рамки должен быть от 15 до 95%.")

    with Image.open(BytesIO(frame), formats=("PNG",)) as image:
        image.load()
        width, height = image.size
        crop = None
        if "guide_bbox" in fields:
            box = tuple(int(value) for value in fields["guide_bbox"][0].split(","))
            if len(box) != 4 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError("Рамка захвата вышла за границы кадра.")
            crop = image.crop(box)

    person_id = f"person_{int(person):04d}"
    session_id = f"session_{int(session):02d}"
    sample_id = uuid4().hex
    relative = Path(person_id) / session_id / sample_id
    destination = DATASET / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1,
        "person_id": person_id,
        "session_id": session_id,
        "sample_id": sample_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "anatomical_eye_side": side,
        "preview_mirrored": mirrored == "true",
        "saved_frame_mirrored_by_app": False,
        "guide_scale_percent": scale,
        "frame_file": "frame.png",
        "width": width,
        "height": height,
    }
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=destination.parent) as staging:
        pending = Path(staging) / "sample"
        pending.mkdir()
        (pending / "frame.png").write_bytes(frame)
        if crop is not None:
            crop.save(pending / "guide_eye.png")
            metadata.update(guide_crop_file="guide_eye.png", guide_crop_bbox_xyxy=box)
        (pending / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(pending, destination)

    return {"path": str(DATASET.relative_to(BASE) / relative), "width": width, "height": height}


class CaptureHandler(BaseHTTPRequestHandler):
    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def respond_json(self, status, result):
        self.respond(status, json.dumps(result, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        if urlsplit(self.path).path == "/":
            self.respond(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path != "/capture":
            self.send_error(404)
            return

        origin = urlsplit(self.headers.get("Origin", ""))
        scheme = "https" if isinstance(self.connection, ssl.SSLSocket) else "http"
        if origin.scheme != scheme or origin.netloc != self.headers.get("Host"):
            self.respond_json(403, {"error": "Откройте страницу приложения напрямую."})
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES or self.headers.get_content_type() != "image/png":
                raise ValueError("Нужен PNG-кадр размером до 32 МБ.")
            frame = self.rfile.read(size)
            if len(frame) != size:
                raise ValueError("Кадр передан не полностью.")
            result = save_frame(frame, parse_qs(target.query, max_num_fields=6))
        except ValueError as error:
            self.respond_json(400, {"error": str(error)})
        except (KeyError, Image.DecompressionBombError):
            self.respond_json(400, {"error": "Проверьте поля формы и размер кадра."})
        except OSError:
            self.log_error("Не удалось прочитать или сохранить кадр.")
            self.respond_json(422, {"error": "Не удалось прочитать или сохранить кадр."})
        else:
            self.respond_json(201, result)


def main():
    parser = argparse.ArgumentParser(description="Съёмка одного глаза")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8513)
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("Укажите --cert и --key вместе.")
    if args.host != "127.0.0.1" and not args.cert:
        parser.error("Для доступа с другого устройства нужен HTTPS.")

    with ThreadingHTTPServer((args.host, args.port), CaptureHandler) as server:
        scheme = "http"
        if args.cert:
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(args.cert, args.key)
            server.socket = tls.wrap_socket(server.socket, server_side=True)
            scheme = "https"
        print(f"Съёмка одного глаза: {scheme}://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
