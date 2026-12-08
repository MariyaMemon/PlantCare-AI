
import os
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =====================================
# 1. PROJECT PATHS
# =====================================

# app.py is inside Plantcare/dataset/dataset/
# Go up to the main Plantcare directory.

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "florascan_model.keras"

CLASS_PATH = BASE_DIR / "models" / "class_names.json"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

TEMPLATE_FOLDER = BASE_DIR / "templates"

STATIC_FOLDER = BASE_DIR / "static"


# =====================================
# 2. FLASK CONFIGURATION
# =====================================

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_FOLDER),
    static_folder=str(STATIC_FOLDER)
)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# =====================================
# 3. CHECK REQUIRED FILES
# =====================================

print("\n========== FLORASCAN AI ==========")

print("Project directory:", BASE_DIR)
print("Model path:", MODEL_PATH)
print("Class names path:", CLASS_PATH)
print("Templates folder:", TEMPLATE_FOLDER)
print("Uploads folder:", UPLOAD_FOLDER)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_PATH}"
    )

if not TEMPLATE_FOLDER.exists():
    raise FileNotFoundError(
        f"Templates folder not found: {TEMPLATE_FOLDER}"
    )

if not (TEMPLATE_FOLDER / "index.html").exists():
    raise FileNotFoundError(
        f"index.html not found inside: {TEMPLATE_FOLDER}"
    )


# =====================================
# 4. LOAD MODEL AND CLASS NAMES
# =====================================

print("\nLoading FloraScan AI model...")

model = load_model(
    str(MODEL_PATH),
    compile=False
)

with open(CLASS_PATH, "r", encoding="utf-8") as file:
    class_data = json.load(file)


# Support different JSON formats

if isinstance(class_data, list):

    class_names = class_data

elif isinstance(class_data, dict):

    if all(isinstance(v, int) for v in class_data.values()):

        # Format: {"Tomato___healthy": 0, ...}

        class_names = [
            name for name, index in sorted(
                class_data.items(),
                key=lambda item: item[1]
            )
        ]

    elif all(str(k).isdigit() for k in class_data.keys()):

        # Format: {"0": "Tomato___healthy", ...}

        class_names = [
            class_data[k] for k in sorted(
                class_data.keys(),
                key=int
            )
        ]

    else:

        raise ValueError(
            "Unsupported class_names.json format"
        )

else:

    raise ValueError(
        "Invalid class_names.json format"
    )


# =====================================
# 5. VERIFY MODEL OUTPUT
# =====================================

model_output_classes = model.output_shape[-1]

if model_output_classes != len(class_names):

    raise ValueError(
        f"Model has {model_output_classes} output classes, "
        f"but class_names.json contains {len(class_names)} names."
    )

print("\nFloraScan AI model loaded successfully!")

print("Total classes:", len(class_names))

print("Model input shape:", model.input_shape)

print("Model output shape:", model.output_shape)


# =====================================
# 6. DISEASE REMEDIES
# =====================================

def get_remedy(disease):

    disease = disease.lower()

    if "healthy" in disease:

        return (
            "Your plant appears healthy! Continue proper watering, "
            "provide adequate sunlight, maintain soil nutrition, "
            "and regularly inspect your plant."
        )

    elif "early_blight" in disease:

        return (
            "Early Blight detected. Remove affected leaves and dispose "
            "of them safely. Avoid watering leaves directly, improve "
            "air circulation, and consult local agricultural guidance "
            "about suitable registered fungicides."
        )

    elif "late_blight" in disease:

        return (
            "Late Blight detected. Remove infected plant material "
            "safely. Avoid wetting foliage, improve air circulation, "
            "and seek local agricultural advice about suitable "
            "disease-control products."
        )

    elif "leaf_mold" in disease:

        return (
            "Leaf Mold detected. Improve ventilation, reduce humidity, "
            "avoid overhead watering, and remove affected leaves."
        )

    elif "bacterial" in disease:

        return (
            "Possible bacterial disease detected. Remove severely "
            "affected plant material, disinfect tools, avoid handling "
            "wet plants, and reduce overhead irrigation."
        )

    elif "mosaic" in disease:

        return (
            "Possible viral mosaic disease detected. Remove severely "
            "infected plants to reduce spread and control insect "
            "vectors. Infected plants generally have no reliable cure."
        )

    elif "powdery_mildew" in disease:

        return (
            "Powdery mildew detected. Remove heavily affected leaves, "
            "improve airflow, avoid overcrowding, and consider an "
            "appropriate registered fungicide."
        )

    else:

        return (
            "A possible plant disease has been identified. Remove "
            "severely damaged leaves where appropriate, improve "
            "air circulation, avoid overwatering, and consult a "
            "local agricultural expert for specific treatment."
        )


# =====================================
# 7. HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================
# 8. MODEL PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:

        return render_template(
            "index.html",
            error="Please select a plant image."
        )

    file = request.files["file"]

    if file.filename == "":

        return render_template(
            "index.html",
            error="No image selected."
        )

    allowed_extensions = {"jpg", "jpeg", "png"}

    filename = secure_filename(file.filename)

    if (
        "." not in filename
        or filename.rsplit(".", 1)[1].lower()
        not in allowed_extensions
    ):

        return render_template(
            "index.html",
            error="Please upload JPG, JPEG, or PNG images only."
        )

    try:

        # Generate unique filename

        extension = filename.rsplit(".", 1)[1].lower()

        unique_filename = str(uuid.uuid4()) + "." + extension

        image_path = UPLOAD_FOLDER / unique_filename

        # Open and validate image

        image = Image.open(file.stream).convert("RGB")

        image = image.resize((224, 224))

        # Save uploaded image

        image.save(image_path)

        # Convert image into array

        image_array = img_to_array(image)

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # MobileNetV2 preprocessing
        # Must match the preprocessing used during training.

        image_array = preprocess_input(image_array)

        # Predict disease

        predictions = model.predict(
            image_array,
            verbose=0
        )

        if len(predictions[0]) != len(class_names):

            raise ValueError(
                "Model output classes do not match class_names.json"
            )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        disease = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # Format disease name

        display_name = disease.replace(
            "___", " - "
        ).replace("_", " ")

        # Get remedy

        remedy = get_remedy(disease)

        image_url = f"/static/uploads/{unique_filename}"

        print("\nPrediction:", display_name)
        print("Confidence:", round(confidence, 2), "%")

        return render_template(
            "index.html",
            prediction=display_name,
            confidence=round(confidence, 2),
            remedy=remedy,
            image_url=image_url
        )

    except Exception as e:

        print("Prediction error:", str(e))

        return render_template(
            "index.html",
            error="Image analysis failed: " + str(e)
        )


# =====================================
# 9. ERROR HANDLING
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image is too large. Maximum size is 10 MB."
    ), 413


# =====================================
# 10. RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    print("Starting FloraScan AI...")

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
