
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

import pandas as pd
import os
import uuid
import zipfile
import shutil
import stat
import json

from ml.training import train_model, predict_value

# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FRONTEND_FOLDER = os.path.abspath(
    os.path.join(BASE_DIR, "../frontend")
)

UPLOAD_FOLDER = os.path.abspath(
    os.path.join(BASE_DIR, "../uploads")
)

CNN_UPLOAD_FOLDER = os.path.abspath(
    os.path.join(BASE_DIR, "cnn_uploads")
)

CNN_MODEL_FOLDER = os.path.abspath(
    os.path.join(BASE_DIR, "cnn_models")
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CNN_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CNN_MODEL_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# ==========================================
# DATASET STORAGE
# ==========================================

datasets = {}
cnn_datasets = {}

# ==========================================
# FRONTEND ROUTES
# ==========================================

@app.route("/")
def home():
    return send_from_directory(FRONTEND_FOLDER, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_FOLDER, filename)


# ==========================================
# MACHINE LEARNING: CSV UPLOAD
# ==========================================

@app.route("/upload-dataset", methods=["POST"])
def upload_dataset():

    try:

        if "dataset" not in request.files:
            return jsonify({"error": "No dataset uploaded"}), 400

        file = request.files["dataset"]

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only CSV files are allowed"}), 400

        dataset_id = str(uuid.uuid4())

        filepath = os.path.join(
            UPLOAD_FOLDER,
            dataset_id + ".csv"
        )

        file.save(filepath)

        df = pd.read_csv(filepath)

        if df.empty or len(df.columns) < 2:
            os.remove(filepath)
            return jsonify({"error": "Invalid or empty dataset"}), 400

        if len(df) > 100000:
            os.remove(filepath)
            return jsonify({"error": "Dataset is too large"}), 400

        datasets[dataset_id] = {
            "path": filepath
        }

        preview = (
            df.head(10)
            .astype(object)
            .where(pd.notna(df.head(10)), "")
            .to_dict(orient="records")
        )

        return jsonify({
            "message": "Dataset uploaded successfully",
            "dataset_id": dataset_id,
            "rows": len(df),
            "columns": df.columns.tolist(),
            "preview": preview
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 400


# ==========================================
# MACHINE LEARNING: TRAIN MODEL
# ==========================================

@app.route("/train-model", methods=["POST"])
def train_ml_model():

    try:

        data = request.get_json(silent=True) or {}

        dataset_id = data.get("dataset_id")
        target = data.get("target")
        features = data.get("features")
        algorithm = data.get("algorithm")
        model_type = data.get("model_type")

        if not dataset_id or dataset_id not in datasets:
            return jsonify({"error": "Please upload a dataset first"}), 400

        if not isinstance(features, list):
            return jsonify({"error": "Invalid independent columns"}), 400

        filepath = datasets[dataset_id]["path"]

        result = train_model(
            filepath,
            target,
            features,
            algorithm,
            model_type
        )

        return jsonify({
            "message": "Model trained successfully",
            "model_id": result["model_id"],
            "metrics": result["metrics"],
            "features": result["features"],
            "target": result["target"],
            "model_type": result["model_type"]
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 400


# ==========================================
# MACHINE LEARNING: PREDICTION
# ==========================================

@app.route("/predict-value", methods=["POST"])
def predict_ml_value():

    try:

        data = request.get_json(silent=True) or {}

        model_id = data.get("model_id")
        values = data.get("values")

        if not model_id:
            return jsonify({"error": "Model ID is missing"}), 400

        if not isinstance(values, dict):
            return jsonify({"error": "Invalid prediction values"}), 400

        result = predict_value(model_id, values)

        return jsonify({
            "message": "Prediction successful",
            "prediction": result["prediction"],
            "target": result["target"]
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 400


# ==========================================
# CNN: SECURE ZIP EXTRACTION
# ==========================================

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".gif"
)


def extract_cnn_dataset(zip_path, destination):

    if not zipfile.is_zipfile(zip_path):
        raise ValueError("The uploaded file is not a valid ZIP file.")

    total_size = 0
    max_uncompressed_size = 1024 * 1024 * 1024

    with zipfile.ZipFile(zip_path, "r") as archive:

        members = archive.infolist()

        if len(members) > 20000:
            raise ValueError("Too many files in the ZIP dataset.")

        for member in members:

            name = member.filename.replace("\\", "/")
            parts = name.split("/")

            if (
                name.startswith("/")
                or ".." in parts
                or not name
            ):
                raise ValueError("Unsafe file path in ZIP dataset.")

            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(
                    "ZIP files containing symbolic links are not allowed."
                )

            total_size += member.file_size

            if total_size > max_uncompressed_size:
                raise ValueError("Extracted dataset is too large.")

        for member in members:

            if member.is_dir():
                continue

            destination_path = os.path.abspath(
                os.path.join(
                    destination,
                    *member.filename.replace("\\", "/").split("/")
                )
            )

            if os.path.commonpath(
                [destination, destination_path]
            ) != destination:
                raise ValueError("Invalid ZIP file path.")

            os.makedirs(
                os.path.dirname(destination_path),
                exist_ok=True
            )

            with archive.open(member) as source:

                with open(destination_path, "wb") as target:
                    shutil.copyfileobj(source, target)


def find_class_directory(extraction_folder):

    current = extraction_folder

    while True:

        subfolders = [
            name for name in os.listdir(current)
            if os.path.isdir(os.path.join(current, name))
        ]

        class_folders = []

        for folder in subfolders:

            folder_path = os.path.join(current, folder)

            images = [
                name for name in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, name))
                and name.lower().endswith(IMAGE_EXTENSIONS)
            ]

            if images:
                class_folders.append(folder)

        if len(class_folders) == 2:
            return current, class_folders

        if len(subfolders) == 1:

            next_folder = os.path.join(
                current,
                subfolders[0]
            )

            if os.path.isdir(next_folder):
                current = next_folder
                continue

        raise ValueError(
            "Your ZIP must contain exactly two class folders, "
            "for example cat/dog or rose/sunflower."
        )


# ==========================================
# CNN: SAVE DATASET METADATA
# ==========================================

def save_cnn_dataset_metadata(dataset_id, dataset_info):

    metadata_path = os.path.join(
        CNN_UPLOAD_FOLDER,
        dataset_id,
        "dataset_metadata.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(dataset_info, f)


# ==========================================
# CNN: GET DATASET METADATA
# ==========================================

def get_cnn_dataset(dataset_id):

    # First check memory.

    if dataset_id in cnn_datasets:
        return cnn_datasets[dataset_id]

    # Recover metadata if Flask restarted.

    dataset_folder = os.path.join(
        CNN_UPLOAD_FOLDER,
        dataset_id
    )

    metadata_path = os.path.join(
        dataset_folder,
        "dataset_metadata.json"
    )

    if not os.path.isfile(metadata_path):
        return None

    with open(metadata_path, "r") as f:
        dataset_info = json.load(f)

    dataset_path = dataset_info.get("path")

    if not dataset_path or not os.path.isdir(dataset_path):
        return None

    cnn_datasets[dataset_id] = dataset_info

    return dataset_info


# ==========================================
# CNN: UPLOAD IMAGE DATASET
# ==========================================

@app.route("/cnn/upload-dataset", methods=["POST"])
def upload_cnn_dataset():

    try:

        if "dataset" not in request.files:
            return jsonify({
                "error": "Please upload a ZIP dataset."
            }), 400

        file = request.files["dataset"]

        if not file.filename.lower().endswith(".zip"):
            return jsonify({
                "error": "Only ZIP files are allowed."
            }), 400

        dataset_id = str(uuid.uuid4())

        dataset_folder = os.path.join(
            CNN_UPLOAD_FOLDER,
            dataset_id
        )

        os.makedirs(dataset_folder, exist_ok=True)

        zip_path = os.path.join(
            CNN_UPLOAD_FOLDER,
            dataset_id + ".zip"
        )

        file.save(zip_path)

        extract_cnn_dataset(
            zip_path,
            dataset_folder
        )

        dataset_path, classes = find_class_directory(
            dataset_folder
        )

        total_images = 0

        for class_name in classes:

            class_path = os.path.join(
                dataset_path,
                class_name
            )

            images = [
                name for name in os.listdir(class_path)
                if os.path.isfile(
                    os.path.join(class_path, name)
                )
                and name.lower().endswith(IMAGE_EXTENSIONS)
            ]

            if len(images) < 5:
                raise ValueError(
                    f"Class '{class_name}' needs at least 5 images."
                )

            total_images += len(images)

        dataset_info = {
            "dataset_id": dataset_id,
            "path": dataset_path,
            "classes": classes,
            "total_images": total_images
        }

        # Save permanently on disk.

        save_cnn_dataset_metadata(
            dataset_id,
            dataset_info
        )

        # Also save in memory.

        cnn_datasets[dataset_id] = dataset_info

        return jsonify({
            "message": "CNN dataset uploaded successfully!",
            "dataset_id": dataset_id,
            "total_images": total_images,
            "classes": classes
        })

    except Exception as e:

        import traceback
        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 400


# ==========================================
# CNN: TRAIN MODEL
# ==========================================

@app.route("/cnn/train", methods=["POST"])
def train_cnn_model():

    try:

        data = request.get_json(silent=True) or {}

        dataset_id = data.get("dataset_id")

        if not dataset_id:
            return jsonify({
                "error": "Please upload a CNN dataset first."
            }), 400

        # Recover dataset even after Flask restart.

        dataset_info = get_cnn_dataset(dataset_id)

        if dataset_info is None:
            return jsonify({
                "error": "CNN dataset not found. Please upload again."
            }), 400

        dataset_path = dataset_info["path"]

        if not os.path.isdir(dataset_path):
            return jsonify({
                "error": "CNN dataset directory not found."
            }), 400

        # Import CNN training module.

        from cnn.training import train_cnn

        result = train_cnn(dataset_path)

        return jsonify({
            "message": "CNN model trained successfully!",
            "training_accuracy": result["training_accuracy"],
            "validation_accuracy": result["validation_accuracy"],
            "classes": result["classes"]
        })

    except Exception as e:

        import traceback
        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 400


# ==========================================
# CNN: IMAGE PREDICTION
# ==========================================

@app.route("/cnn/predict", methods=["POST"])
def predict_cnn_image():

    image_path = None

    try:

        if "image" not in request.files:
            return jsonify({
                "error": "Please upload an image."
            }), 400

        image_file = request.files["image"]

        if not image_file.filename:
            return jsonify({
                "error": "Please select an image."
            }), 400

        extension = os.path.splitext(
            image_file.filename
        )[1].lower()

        if extension not in IMAGE_EXTENSIONS:
            return jsonify({
                "error": "Please upload JPG, JPEG, PNG, BMP or GIF."
            }), 400

        image_path = os.path.join(
            CNN_UPLOAD_FOLDER,
            str(uuid.uuid4()) + extension
        )

        image_file.save(image_path)

        from cnn.training import predict_cnn

        result = predict_cnn(image_path)

        return jsonify({
            "message": "Image prediction successful!",
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"]
        })

    except Exception as e:

        import traceback
        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 400

    finally:

        if image_path and os.path.exists(image_path):
            os.remove(image_path)


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Uploaded file is too large. Please use a smaller file."
    }), 413


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
