import argparse
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

import cv2
import numpy as np


BASE = Path(__file__).resolve().parent
ROOT = BASE / "data" / "selfie_rgb" / "samples"

WINDOW = "Iris annotation"

# Значения пикселей в маске.
CLASSES = {
    0: ("Background / erase", (0, 0, 0)),
    1: ("Visible iris", (0, 200, 0)),
    2: ("Visible pupil", (220, 100, 0)),
    3: ("Occlusion / reflection", (0, 0, 230)),
    255: ("Uncertain", (0, 220, 220)),
}


def annotate(path):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Не удалось прочитать: {path}")
        return "skip"

    height, width = image.shape[:2]

    mask_path = path.with_name(path.stem + "_mask.png")
    annotation_path = path.with_name(path.stem + "_annotation.json")

    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if mask is None or mask.dtype != np.uint8 or mask.shape != (height, width):
            raise ValueError(f"Неверный формат или размер маски: {mask_path}")

        if not set(np.unique(mask)).issubset(CLASSES):
            raise ValueError(f"Неизвестные классы в маске: {mask_path}")
    else:
        mask = np.zeros((height, width), dtype=np.uint8)

    # Увеличение используется только для удобства разметки.
    scale = min(3.0, 1200 / width, 650 / height)
    display_width = max(1, round(width * scale))
    display_height = max(1, round(height * scale))

    points = []
    history = []
    selected = 1
    overlay_enabled = True
    message = ""

    def mouse(event, x, y, flags, parameter):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if not (0 <= x < display_width and 0 <= y < display_height):
            return

        px = min(width - 1, int(x * width / display_width))
        py = min(height - 1, int(y * height / display_height))
        points.append((px, py))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse)

    absolute_path = path.resolve()
    display_path = absolute_path.relative_to(BASE) if absolute_path.is_relative_to(BASE) else absolute_path
    print(f"\nРазметка: {display_path}")

    while True:
        frame = image.copy()

        if overlay_enabled:
            colors = np.zeros_like(image)

            for value, (_, color) in CLASSES.items():
                colors[mask == value] = color

            marked = mask != 0
            blended = cv2.addWeighted(image, 0.6, colors, 0.4, 0)
            frame[marked] = blended[marked]

        frame = cv2.resize(
            frame,
            (display_width, display_height),
            interpolation=cv2.INTER_LINEAR,
        )

        display_points = [
            (
                round(x * display_width / width),
                round(y * display_height / height),
            )
            for x, y in points
        ]

        if len(display_points) >= 2:
            cv2.polylines(
                frame,
                [np.array(display_points, dtype=np.int32)],
                False,
                (255, 255, 255),
                1,
            )

        for point in display_points:
            cv2.circle(frame, point, 3, (255, 255, 255), -1)

        panel = np.full(
            (140, display_width, 3),
            35,
            dtype=np.uint8,
        )

        lines = [
            f"Class: {CLASSES[selected][0]}",
            "1 iris | 2 pupil | 3 occlusion | 4 uncertain | 0 erase",
            "Click points -> Enter: fill | Backspace: remove point",
            "C: cancel polygon | U: undo fill | V: overlay",
            "S: save + next | N: skip | Q: quit",
            message,
        ]

        for index, line in enumerate(lines):
            cv2.putText(
                panel,
                line,
                (8, 20 + index * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

        cv2.imshow(WINDOW, np.vstack([frame, panel]))
        key = cv2.waitKey(30) & 0xFF

        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"

        if key == ord("q"):
            return "quit"

        if key == ord("n"):
            return "skip"

        if key in (ord("0"), ord("1"), ord("2"), ord("3"), ord("4")):
            selected = {
                ord("0"): 0,
                ord("1"): 1,
                ord("2"): 2,
                ord("3"): 3,
                ord("4"): 255,
            }[key]

        elif key in (8, 127):
            if points:
                points.pop()

        elif key == ord("c"):
            points.clear()

        elif key == ord("v"):
            overlay_enabled = not overlay_enabled

        elif key == ord("u"):
            if history:
                mask = history.pop()
                points.clear()
                message = "Last fill undone"

        elif key in (10, 13):
            if len(points) < 3:
                message = "Choose at least 3 points"
                continue

            history.append(mask.copy())
            history = history[-30:]

            cv2.fillPoly(
                mask,
                [np.array(points, dtype=np.int32)],
                selected,
            )

            points.clear()
            message = "Polygon filled"

        elif key == ord("s"):
            if points:
                message = "Finish polygon with Enter or cancel with C"
                continue

            if not np.any(mask == 1):
                message = "Mark visible iris first, or N to skip"
                continue

            # Сохраняем маску без изменения размера и значений классов.
            temporary_mask = mask_path.with_name(
                mask_path.stem + ".tmp.png"
            )

            if not cv2.imwrite(str(temporary_mask), mask):
                raise OSError("Не удалось записать маску")

            os.replace(temporary_mask, mask_path)

            metadata = {
                "schema_version": 1,
                "image_file": path.name,
                "image_sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
                "mask_file": mask_path.name,
                "width": width,
                "height": height,
                "annotation_type": "manual",
                "review_status": "needs_review",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "classes": {
                    str(value): name
                    for value, (name, _) in CLASSES.items()
                },
                "pixel_counts": {
                    str(value): int(np.count_nonzero(mask == value))
                    for value in CLASSES
                },
            }

            temporary_json = annotation_path.with_suffix(".tmp.json")
            temporary_json.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_json, annotation_path)

            print(f"Сохранено: {mask_path.name}")
            return "saved"


def main():
    parser = argparse.ArgumentParser(description="Ручная разметка фрагментов глаз")
    parser.add_argument("images", nargs="*", type=Path, help="фрагменты для разметки")
    args = parser.parse_args()
    for path in args.images:
        if path.name not in {"image_left.png", "image_right.png"} or not path.is_file():
            parser.error(f"Нужен существующий image_left.png или image_right.png: {path}")

    files = args.images or sorted(
        path
        for name in ("image_left.png", "image_right.png")
        for path in ROOT.glob(f"person_*/session_*/*/{name}")
    )

    if not files:
        print(f"Не найдены фрагменты глаз в:\n{ROOT}")
        return

    print(f"Найдено фрагментов: {len(files)}")
    print("Переключи клавиатуру на английскую раскладку.")
    print("Сохранённые маски загружаются при повторном запуске.")

    try:
        for path in files:
            if annotate(path) == "quit":
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
