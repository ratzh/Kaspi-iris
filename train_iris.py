import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "selfie_rgb" / "samples"

TRAIN_PEOPLE = (
    "person_0001",
    "person_0003",
    "person_0004",
)

SIZE = (160, 288)  # Высота, ширина
EPOCHS = 200
SEED = 42
IGNORE_LABEL = 255

CLASSES = {
    0: "background",
    1: "visible_iris",
    2: "visible_pupil",
    3: "occlusion_reflection",
}

PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[1] = (0, 200, 0)
PALETTE[2] = (0, 100, 255)
PALETTE[3] = (230, 0, 0)
PALETTE[255] = (220, 220, 0)


class Block(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1),
            nn.ReLU(),
        )


class TinyUNet(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.encoder1 = Block(3, 16)
        self.encoder2 = Block(16, 32)
        self.center = Block(32, 64)
        self.decoder2 = Block(64 + 32, 32)
        self.decoder1 = Block(32 + 16, 16)
        self.output = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        first = self.encoder1(x)
        second = self.encoder2(F.max_pool2d(first, 2))
        center = self.center(F.max_pool2d(second, 2))

        up = F.interpolate(
            center,
            size=second.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        up = self.decoder2(torch.cat([up, second], dim=1))

        up = F.interpolate(
            up,
            size=first.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        up = self.decoder1(torch.cat([up, first], dim=1))
        return self.output(up)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlay(image, mask):
    result = image.copy()
    marked = mask != 0
    result[marked] = (
        image[marked] * 0.55 + PALETTE[mask[marked]] * 0.45
    ).astype(np.uint8)
    return result


def resize_rgb(image, size):
    height, width = size
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def images_to_tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0


def read_examples(baseline_run=None):
    examples = []
    allowed_labels = set(CLASSES) | {IGNORE_LABEL}
    baseline = {}
    if baseline_run is not None:
        manifest = json.loads((baseline_run / "manifest.json").read_text(encoding="utf-8"))
        if {row["person_id"] for row in manifest["examples"]} != set(TRAIN_PEOPLE):
            raise SystemExit("Базовый запуск должен содержать участников 1, 3 и 4.")
        for row in manifest["examples"]:
            image = BASE / row["image"]
            mask = image.with_name(image.stem + "_mask.png")
            if file_hash(image) != row["image_sha256"] or file_hash(mask) != row["mask_sha256"]:
                raise SystemExit(f"Базовая пара изменилась: {image}")
            baseline.setdefault(row["person_id"], []).append(mask)

    people = TRAIN_PEOPLE + ("person_0005",) if baseline else TRAIN_PEOPLE
    for person_id in people:
        person_dir = DATA / person_id
        session = "session_02" if person_id == "person_0005" else "session_*"
        masks = baseline.get(person_id)
        if masks is None:
            masks = sorted(person_dir.glob(f"{session}/*/image_*_mask.png"))

        if not masks:
            raise SystemExit(
                f"У {person_id} нет сохранённых масок.\n"
                "Разметь хотя бы один глаз в annotate.py и нажми S."
            )

        print(f"{person_id}: {len(masks)} масок", flush=True)

        for mask_path in masks:
            stem = mask_path.stem.removesuffix("_mask")
            image_path = mask_path.with_name(f"{stem}.png")
            annotation_path = mask_path.with_name(
                f"{stem}_annotation.json"
            )

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

            if image is None or mask is None:
                raise SystemExit(f"Не удалось прочитать пару: {mask_path}")

            if mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
                raise SystemExit(
                    f"Маска должна быть 8-битной, одноканальной "
                    f"и совпадать с размером фото: {mask_path}"
                )

            if not set(np.unique(mask)).issubset(allowed_labels):
                raise SystemExit(f"Неизвестные классы в маске: {mask_path}")

            if not np.any(mask == 1):
                raise SystemExit(f"В маске нет радужки: {mask_path}")

            if not annotation_path.is_file():
                raise SystemExit(f"Не найден файл разметки: {annotation_path}")

            annotation = json.loads(
                annotation_path.read_text(encoding="utf-8")
            )
            image_sha256 = file_hash(image_path)

            if annotation.get("image_sha256") != image_sha256:
                raise SystemExit(
                    f"Разметка относится к другой версии фото: {image_path}"
                )

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            target_size = (SIZE[1], SIZE[0])

            resized_image = resize_rgb(rgb, SIZE)
            resized_mask = cv2.resize(
                mask, target_size, interpolation=cv2.INTER_NEAREST
            )

            if not np.any(resized_mask == 1):
                raise SystemExit(
                    f"Радужка исчезла при уменьшении маски: {mask_path}"
                )

            examples.append({
                "person_id": person_id,
                "image_path": image_path,
                "mask_path": mask_path,
                "image_sha256": image_sha256,
                "image": rgb,
                "mask": mask,
                "x": resized_image,
                "y": resized_mask,
            })

    return examples


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось сохранить: {path}")


def main():
    parser = argparse.ArgumentParser(description="Обучение сегментации радужки V2")
    parser.add_argument(
        "--extend-with-person-5-session-2", type=Path, metavar="BASELINE_RUN",
        help="добавить маски №5 из сеанса 2 к точной выборке базового запуска",
    )
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    examples = read_examples(args.extend_with_person_5_session_2)
    print(f"Всего обучающих фрагментов: {len(examples)}", flush=True)

    images = np.stack([item["x"] for item in examples])
    masks = np.stack([item["y"] for item in examples])

    x = images_to_tensor(images)
    y = torch.from_numpy(masks).long()

    counts = torch.bincount(
        y[y != IGNORE_LABEL], minlength=len(CLASSES)
    ).float()

    missing = [
        name for label, name in CLASSES.items() if counts[label] == 0
    ]
    if missing:
        raise SystemExit(
            "В обучающих масках нет пикселей классов: "
            + ", ".join(missing)
            + ". Проверь разметку участников 1, 3 и 4."
        )

    weights = torch.sqrt(counts.sum() / counts)
    weights /= weights.mean()

    model = TinyUNet()
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        ignore_index=IGNORE_LABEL,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(examples))
        total_loss = 0.0

        for indices in order.split(4):
            optimizer.zero_grad()
            loss = criterion(model(x[indices]), y[indices])

            if not torch.isfinite(loss):
                raise SystemExit(f"Некорректный loss на эпохе {epoch}.")

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)

        mean_loss = total_loss / len(examples)
        history.append((epoch, mean_loss))

        if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"train loss: {mean_loss:.6f}",
                flush=True,
            )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = BASE / "runs" / f"iris_v2_{run_id}"
    output.mkdir(parents=True, exist_ok=False)

    torch.save({
        "architecture": "TinyUNet_v1",
        "state_dict": model.state_dict(),
        "input_height_width": SIZE,
        "input_color": "RGB",
        "input_scale": "divide_by_255",
        "classes": CLASSES,
        "ignore_index": IGNORE_LABEL,
        "seed": SEED,
        "epochs": EPOCHS,
    }, output / "model.pt")

    with (output / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss"])
        writer.writerows(history)

    train_people = sorted({item["person_id"] for item in examples})
    manifest = {
        "train_people": train_people,
        "comparison_people": [
            person for person in ("person_0002", "person_0005", "person_0006", "person_0007")
            if person not in train_people
        ],
        "examples": [
            {
                "person_id": item["person_id"],
                "image": str(item["image_path"].relative_to(BASE)),
                "image_sha256": item["image_sha256"],
                "mask_sha256": file_hash(item["mask_path"]),
            }
            for item in examples
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model.eval()
    with torch.inference_mode():
        for index, item in enumerate(examples, start=1):
            logits = F.interpolate(
                model(x[index - 1:index]),
                size=item["mask"].shape,
                mode="bilinear",
                align_corners=False,
            )
            prediction = logits.argmax(dim=1)[0].numpy().astype(np.uint8)

            write_png(
                output / f"{index:02d}_prediction_mask.png", prediction
            )

            preview = np.concatenate([
                item["image"],
                overlay(item["image"], item["mask"]),
                overlay(item["image"], prediction),
            ], axis=1)
            write_png(
                output / f"{index:02d}_train_preview.png",
                cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
            )

    print(f"\nРезультаты: {output}")
    print("На превью показаны обучающие снимки.")


if __name__ == "__main__":
    main()
