import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import tensorflow as tf
from severity import analyze_leaf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = tf.keras.models.load_model(os.path.join(ROOT, "models", "disease.keras"))
class_names = json.load(open(os.path.join(ROOT, "models", "class_names.json")))

if len(sys.argv) < 2:
    sys.exit("Usage: python backend\\predict_test.py path\\to\\leaf.jpg")
img_bgr = cv2.imread(sys.argv[1])
if img_bgr is None:
    sys.exit("Could not read the image: " + sys.argv[1])

rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
rgb = cv2.resize(rgb, (224, 224)).astype("float32")
probs = model.predict(rgb[None, ...], verbose=0)[0]
top3 = np.argsort(probs)[::-1][:3]

print("\n--- Disease model: top 3 guesses ---")
for i in top3:
    crop, disease = class_names[i].split("___")
    print(f"{crop:12s} {disease.replace('_', ' '):35s} {probs[i]*100:5.1f}%")

crop, disease = class_names[top3[0]].split("___")
confidence = probs[top3[0]] * 100
is_healthy = "healthy" in disease.lower()

res = analyze_leaf(img_bgr, is_healthy=is_healthy)
print("\n--- Result ---")
print("Crop    :", crop)
print("Disease :", disease.replace("_", " "))
print(f"Confidence: {confidence:.1f}%" + ("   (low: try a clearer photo)" if confidence < 70 else ""))
print(f"Severity: {res['percent']}%  ->  {res['label']}")

if res["overlay"] is not None:
    out = os.path.join(ROOT, "data", "overlay.jpg")
    cv2.imwrite(out, res["overlay"])
    print("Saved overlay image:", out)