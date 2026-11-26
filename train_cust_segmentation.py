import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_iris import TinyUNet, images_to_tensor, overlay, resize_rgb, write_png


BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "cust-iris" / "CUST-Iris"
SIZE = (96, 96)
SEED = 42


def read_pairs():
    images = {path.stem: path for path in (DATA / "CUST-Iris-V1").glob("*.jpg")}
    masks = {path.stem: path for path in (DATA / "CUST-Iris-V1-Masks").glob("*.png")}
    if not images or images.keys() != masks.keys():
        raise SystemExit("Нужны парные JPG и PNG с одинаковыми именами в CUST-Iris-V1 и CUST-Iris-V1-Masks.")
    return [(name.split("_")[0], images[name], masks[name]) for name in sorted(images)]


def load_pair(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None or mask is None or mask.shape != image.shape[:2]:
        raise ValueError(f"Не удалось прочитать совместимую пару: {image_path.name}")
    if mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 255)) or not np.any(mask):
        raise ValueError(f"Ожидалась бинарная маска радужки: {mask_path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (mask == 255).astype(np.uint8)


def make_loader(pairs, shuffle=False):
    images, masks = [], []
    for _, image_path, mask_path in pairs:
        image, mask = load_pair(image_path, mask_path)
        images.append(resize_rgb(image, SIZE))
        masks.append(cv2.resize(mask, SIZE[::-1], interpolation=cv2.INTER_NEAREST))
    dataset = TensorDataset(images_to_tensor(np.stack(images)), torch.from_numpy(np.stack(masks)))
    return DataLoader(dataset, batch_size=16, shuffle=shuffle)


@torch.inference_mode()
def mean_iou(model, loader):
    model.eval()
    scores = []
    for images, masks in loader:
        prediction = model(images).argmax(dim=1).bool()
        expected = masks.bool()
        intersection = (prediction & expected).sum(dim=(1, 2))
        union = (prediction | expected).sum(dim=(1, 2))
        scores.extend((intersection / union).tolist())
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description="Бинарная сегментация радужки на CUST-Iris")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должен быть положительным")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    pairs = read_pairs()
    people = np.random.default_rng(SEED).permutation(sorted({person for person, _, _ in pairs}))
    if len(people) < 10:
        raise SystemExit("Нужно хотя бы 10 участников для разделения выборки.")
    holdout = len(people) // 10
    splits = {
        "train": people[:-2 * holdout],
        "validation": people[-2 * holdout:-holdout],
        "test": people[-holdout:],
    }
    split_pairs = {}
    for name, ids in splits.items():
        allowed = set(ids)
        split_pairs[name] = [pair for pair in pairs if pair[0] in allowed]
        print(f"{name}: {len(ids)} участников, {len(split_pairs[name])} пар", flush=True)

    train = make_loader(split_pairs["train"], shuffle=True)
    validation = make_loader(split_pairs["validation"])
    model = TinyUNet(num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]))
    best_iou = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, masks in train:
            optimizer.zero_grad()
            loss = criterion(model(images), masks.long())
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
        score = mean_iou(model, validation)
        history.append({"epoch": epoch, "loss": total_loss / len(train.dataset), "validation_iou": score})
        print(f"Epoch {epoch}/{args.epochs} | validation IoU {score:.1%}", flush=True)
        if score > best_iou:
            best_iou = score
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    test_iou = mean_iou(model, make_loader(split_pairs["test"]))
    output = BASE / "runs" / ("cust_binary_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    torch.save({
        "architecture": "TinyUNet_v1", "state_dict": best_state, "input_height_width": SIZE,
        "input_color": "RGB", "input_scale": "divide_by_255",
        "classes": {0: "background", 1: "visible_iris"},
    }, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps({
        "seed": SEED, "people": {name: ids.tolist() for name, ids in splits.items()},
        "pair_counts": {name: len(items) for name, items in split_pairs.items()},
        "best_epoch": best_epoch, "history": history, "test_mean_iou": test_iou,
    }, indent=2) + "\n", encoding="utf-8")

    with torch.inference_mode():
        for _, image_path, mask_path in split_pairs["test"][::holdout][:8]:
            image, mask = load_pair(image_path, mask_path)
            logits = model(images_to_tensor(resize_rgb(image, SIZE)[None]))
            prediction = torch.nn.functional.interpolate(
                logits, size=mask.shape, mode="bilinear", align_corners=False,
            ).argmax(dim=1)[0].numpy()
            preview = np.concatenate([image, overlay(image, mask), overlay(image, prediction)], axis=1)
            write_png(output / f"{image_path.stem}_preview.png", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    print(f"Test IoU: {test_iou:.1%}\nРезультаты: {output}")


if __name__ == "__main__":
    main()
