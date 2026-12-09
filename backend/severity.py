"""
Disease severity estimation using OpenCV (HSV colour segmentation).

Idea:
  1. Find the leaf (green + yellow/brown pixels), ignore the background.
  2. Inside the leaf, find damaged pixels (yellow/brown/dark necrotic areas).
  3. severity % = damaged area / total leaf area * 100

Install:  pip install opencv-python numpy
Test:     python severity.py path/to/leaf.jpg
"""
import sys
import cv2
import numpy as np

# HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
GREEN_LO, GREEN_HI = (34, 40, 40), (90, 255, 255)
DAMAGE_LO, DAMAGE_HI = (5, 50, 40), (33, 255, 255)   # yellow / orange / brown
DARK_V = 70                                          # very dark = necrotic spot


def severity_label(percent, is_healthy=False):
    """Map percentage to a category."""
    if is_healthy or percent < 2:
        return "Healthy"
    if percent < 15:
        return "Mild"
    if percent < 40:
        return "Moderate"
    return "Severe"


def analyze_leaf(img_bgr, is_healthy=False, make_overlay=True):
    """
    img_bgr    : image as read by cv2.imread / cv2.imdecode
    is_healthy : pass True if the CNN predicted a 'healthy' class
    Returns dict: percent, label, leaf_found, overlay (BGR image or None)
    """
    # resize so the maths is fast and consistent
    h, w = img_bgr.shape[:2]
    scale = 300 / max(h, w)
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    green = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
    damage = cv2.inRange(hsv, DAMAGE_LO, DAMAGE_HI)

    # 1. leaf mask = largest blob of green/yellow/brown, holes filled
    candidate = cv2.bitwise_or(green, damage)
    kernel = np.ones((5, 5), np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    leaf_mask = np.zeros(candidate.shape, np.uint8)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(leaf_mask, [biggest], -1, 255, thickness=cv2.FILLED)

    leaf_area = int(np.count_nonzero(leaf_mask))
    if leaf_area < 0.05 * leaf_mask.size:
        return {"percent": 0.0, "label": "No leaf detected",
                "leaf_found": False, "overlay": None}

    # 2. damaged pixels inside the leaf
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, DARK_V))
    diseased = cv2.bitwise_and(cv2.bitwise_or(damage, dark), leaf_mask)
    diseased = cv2.morphologyEx(diseased, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 3. percentage
    percent = round(100.0 * np.count_nonzero(diseased) / leaf_area, 1)
    if is_healthy:
        percent = min(percent, 1.0)   # trust the CNN when it says healthy

    overlay = None
    if make_overlay:
        overlay = img.copy()
        overlay[diseased > 0] = (0, 0, 255)                   # damage in red
        overlay = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
        outline, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, outline, -1, (0, 200, 0), 2)  # leaf outline in green

    return {"percent": percent, "label": severity_label(percent, is_healthy),
            "leaf_found": True, "overlay": overlay}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python severity.py leaf.jpg [healthy]")
    image = cv2.imread(sys.argv[1])
    if image is None:
        sys.exit("Could not read image")
    result = analyze_leaf(image, is_healthy=(len(sys.argv) > 2 and sys.argv[2] == "healthy"))
    print(f"Severity: {result['percent']}%  ->  {result['label']}")
    if result["overlay"] is not None:
        cv2.imwrite("severity_overlay.jpg", result["overlay"])
        print("Saved severity_overlay.jpg (red = damaged area, green line = leaf outline)")
