import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.utils import image_dataset_from_directory
from PIL import Image


IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FOLDER = os.path.abspath(
    os.path.join(BASE_DIR, "../cnn_models")
)

os.makedirs(MODEL_FOLDER, exist_ok=True)


def train_cnn(dataset_path):

    classes = sorted([
        folder for folder in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, folder))
    ])

    if len(classes) != 2:
        raise ValueError("Please upload a dataset containing exactly two classes.")

    for class_name in classes:

        class_path = os.path.join(dataset_path, class_name)

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".gif")
            )
        ]

        if len(images) < 5:
            raise ValueError(
                f"Class {class_name} needs at least 5 images."
            )

    train_data = image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=classes
    )

    validation_data = image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=classes
    )

    model = models.Sequential([

        layers.Input(shape=(128, 128, 3)),

        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.3),

        layers.Dense(2, activation="softmax")

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS
    )

    model_path = os.path.join(
        MODEL_FOLDER,
        "flower_cnn.keras"
    )

    model.save(model_path)

    metadata_path = os.path.join(
        MODEL_FOLDER,
        "classes.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(classes, f)

    training_accuracy = (
        float(history.history["accuracy"][-1]) * 100
    )

    validation_accuracy = (
        float(history.history["val_accuracy"][-1]) * 100
    )

    return {
        "training_accuracy": training_accuracy,
        "validation_accuracy": validation_accuracy,
        "classes": classes
    }


def predict_cnn(image_path):

    model_path = os.path.join(
        MODEL_FOLDER,
        "flower_cnn.keras"
    )

    metadata_path = os.path.join(
        MODEL_FOLDER,
        "classes.json"
    )

    if not os.path.exists(model_path):
        raise ValueError("Please train the CNN model first.")

    model = tf.keras.models.load_model(model_path)

    with open(metadata_path, "r") as f:
        classes = json.load(f)

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    return {
        "predicted_class": classes[predicted_index],
        "confidence": float(predictions[predicted_index]) * 100
    }
