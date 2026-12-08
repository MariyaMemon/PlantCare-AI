
import os
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

# 1. Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Actual PlantVillage dataset location
DATASET_DIR = (
    PROJECT_DIR / "dataset" / "dataset" /
    "plantvillage dataset" / "color"
)

# 3. Output directory
OUTPUT_DIR = PROJECT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 4. Check dataset
if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder does not exist: {DATASET_DIR}"
    )

class_folders = [
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
    and any(
        f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        for f in folder.iterdir()
        if f.is_file()
    )
]

if len(class_folders) < 2:
    raise FileNotFoundError(
        "Disease class folders not found. "
        "Please check the color folder structure."
    )

print("Dataset found:", DATASET_DIR)
print("Number of disease classes:", len(class_folders))

for folder in class_folders:
    print(folder.name)

# 5. Training settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5

# 6. Load and split dataset
datagen = ImageDataGenerator(
    preprocessing_function=
    tf.keras.applications.mobilenet_v2.preprocess_input,
    validation_split=0.20
)

train_data = datagen.flow_from_directory(
    str(DATASET_DIR),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=42
)

val_data = datagen.flow_from_directory(
    str(DATASET_DIR),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=42
)

# 7. Load MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# 8. Build classification model
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)

predictions = Dense(
    train_data.num_classes,
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

# 9. Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 10. Train model
model.summary()

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# 11. Save trained model
model_path = OUTPUT_DIR / "florascan_model.keras"
model.save(model_path)

# 12. Save class names
class_names = list(train_data.class_indices.keys())

with open(OUTPUT_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nTraining completed successfully!")
print("Model saved at:", model_path)
print("Class names saved successfully!")
