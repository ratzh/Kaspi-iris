from pathlib import Path
import json
import cv2
import iris
import numpy as np

BASE = Path(__file__).resolve().parent
IMAGE = BASE / "open-iris-reference/tests/e2e_tests/pipelines/mocks/inputs/anonymized.png"
OUTPUT = BASE / "output"

image = cv2.imread(str(IMAGE), cv2.IMREAD_GRAYSCALE)
if image is None:
    raise RuntimeError(f"Не удалось прочитать изображение: {IMAGE}")

print("Размер изображения:", image.shape)
print("Загружаем pipeline...")
pipeline = iris.IRISPipeline()

print("Обрабатываем изображение...")
result = pipeline(
    iris.IRImage(
        img_data=image,
        image_id="test_eye",
        eye_side="right",
    )
)

if result.get("error") is not None:
    print("Ошибка обработки:")
    print(result["error"])
    raise SystemExit(1)

template = result.get("iris_template")
if template is None:
    raise RuntimeError("Pipeline не вернул шаблон")

# Pipeline может вернуть объект или уже сериализованный словарь.
if hasattr(template, "serialize"):
    template = template.serialize()

def convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Неизвестный тип: {type(value)}")

OUTPUT.mkdir(exist_ok=True)
output_file = OUTPUT / "iris_template.json"

with output_file.open("w", encoding="utf-8") as file:
    json.dump(template, file, default=convert, indent=2)

print("IrisCode и маска сохранены:")
print(output_file)