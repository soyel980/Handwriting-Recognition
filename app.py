from flask import Flask, render_template, request, jsonify

import io
import base64
from PIL import Image
import tensorflow as tf
import numpy as np
import cv2
import os
import time

app = Flask(__name__)

# ============================================
# Configuration
# ============================================

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ============================================
# Load Model
# ============================================

model = tf.keras.models.load_model("best_emnist_model.keras")

# EMNIST ByClass labels
characters = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

# ============================================
# Home
# ============================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================
# Prediction
# ============================================

@app.route("/predict", methods=["POST"])
def predict():

    start_time = time.time()

    if "image" not in request.files:

        return jsonify({

            "error":"No image uploaded."

        })

    file = request.files["image"]

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        "digit.png"
    )

    file.save(filepath)

    # ------------------------------------
    # Read Image
    # ------------------------------------

    img = cv2.imread(
        filepath,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:

        return jsonify({

            "error":"Unable to read image."

        })

    # ------------------------------------
    # Resize
    # ------------------------------------

    img = cv2.resize(img, (28, 28))

    # The CNN expects bright foreground pixels on a dark background.
    # Keep this 8-bit version for the preview before normalizing it.
    model_input_pixels = 255 - img

    # ------------------------------------
    # Normalize
    # ------------------------------------

    img = model_input_pixels.astype(np.float32) / 255.0

    img = img.reshape(1, 28, 28, 1)

    # Encode the post-processed 28×28 tensor values for the UI preview.
    # It is created after resize, normalization, and inversion so it displays
    # the same pixels that are supplied to the CNN.
    preview_ok, preview_buffer = cv2.imencode(".png", model_input_pixels)

    if not preview_ok:
        return jsonify({"error": "Unable to prepare model preview."})

    processed_image = (
        "data:image/png;base64,"
        + base64.b64encode(preview_buffer.tobytes()).decode("ascii")
    )

    # ------------------------------------
    # Prediction
    # ------------------------------------

    prediction = model.predict(
        img,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(prediction))

    predicted_character = characters[predicted_index]

    confidence = float(
        prediction[predicted_index] * 100
    )

    # ------------------------------------
    # Top 10 Predictions
    # ------------------------------------

    top_indices = np.argsort(prediction)[::-1][:10]

    top_predictions = []

    for idx in top_indices:

        top_predictions.append({

            "char": characters[int(idx)],

            "confidence": round(
                float(prediction[idx] * 100),
                2
            )

        })

    # ------------------------------------
    # Processing Time
    # ------------------------------------

    processing_time = round(

        (time.time() - start_time) * 1000,

        2

    )

    # ------------------------------------
    # Response
    # ------------------------------------

    return jsonify({

        "prediction": predicted_character,

        "confidence": round(confidence, 2),

        "processing_time": processing_time,

        "top_predictions": top_predictions,

        "processed_image": processed_image

    })


# ============================================
# Run
# ============================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
