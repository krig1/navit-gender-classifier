"""Flask app:"""

from __future__ import annotations

import io

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

from data_utils import MAX_PATCHES, patchify_image
from model import NaViTClassifier

app = Flask(__name__)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_PATH = "./model.pt"

_model = None


def get_model() -> NaViTClassifier:
    global _model
    if _model is None:
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        max_patches = ckpt.get("max_patches", MAX_PATCHES)
        model = NaViTClassifier(max_patches=max_patches)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE)
        model.eval()
        _model = model
    return _model


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    try:
        image = Image.open(io.BytesIO(file.read()))
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not read image: {exc}"}), 400

    width, height = image.size

    model = get_model()
    max_patches = model.max_patches
    patches, mask = patchify_image(image, max_patches=max_patches)
    patches = patches.unsqueeze(0).to(DEVICE)
    mask = mask.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob = model(patches, mask).item()

    label = "Male" if prob >= 0.5 else "Female"
    return jsonify({
        "prediction": label,
        "probability": prob,
        "width": width,
        "height": height,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
