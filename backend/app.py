import os, base64
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json
import cv2
import numpy as np
import requests
import tensorflow as tf
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from severity import analyze_leaf
from yield_model import estimate_risk, crop_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND = os.path.join(ROOT, "frontend")

print("Loading model...")
model = tf.keras.models.load_model(os.path.join(ROOT, "models", "disease.keras"))
class_names = json.load(open(os.path.join(ROOT, "models", "class_names.json")))
print("Model ready:", len(class_names), "classes")

app = Flask(__name__, static_folder=FRONTEND, static_url_path="")
CORS(app)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def get_weather(lat, lon):
    default = {"temp": 28, "humidity": 70, "rain": 0.0, "live": False}
    if lat is None or lon is None:
        return default
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation"},
            timeout=6)
        c = r.json()["current"]
        return {"temp": round(c["temperature_2m"]),
                "humidity": round(c["relative_humidity_2m"]),
                "rain": c["precipitation"], "live": True}
    except Exception:
        return default


@app.route("/")
def home():
    return send_from_directory(FRONTEND, "index.html")


@app.route("/health")
def health():
    return jsonify(status="ok", classes=len(class_names))


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="Could not read this image. Try a JPG or PNG."), 400

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224)).astype("float32")
    probs = model.predict(rgb[None, ...], verbose=0)[0]
    i = int(np.argmax(probs))
    raw_crop, raw_disease = class_names[i].split("___")
    confidence = float(probs[i] * 100)
    healthy = "healthy" in raw_disease.lower()

    sev = analyze_leaf(img, is_healthy=healthy)
    if not sev["leaf_found"]:
        return jsonify(error="No leaf detected. Upload a clear close-up of a single leaf."), 422

    weather = get_weather(num(request.form.get("lat")), num(request.form.get("lon")))
    risk = estimate_risk(raw_crop, sev["percent"], weather["temp"],
                         weather["humidity"], num(request.form.get("ph")))

    ok, buf = cv2.imencode(".jpg", sev["overlay"])
    overlay = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    return jsonify(
        crop=crop_key(raw_crop),
        disease=raw_disease.replace("_", " ").strip(),
        confidence=round(confidence, 1),
        low_confidence=confidence < 60,
        severity_percent=sev["percent"],
        severity_label=sev["label"],
        yield_risk=risk["yield_risk"],
        yield_loss=risk["yield_loss"],
        weather=weather,
        overlay=overlay,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)