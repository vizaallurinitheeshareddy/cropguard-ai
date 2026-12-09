# Approximate ideal ranges (temp C, humidity %, soil pH).
# These are general agronomy values. Verify against FAO/ICAR sources before citing.
REQ = {
    "Tomato":     {"temp": (18, 30), "hum": (50, 80), "ph": (6.0, 6.8)},
    "Potato":     {"temp": (15, 24), "hum": (60, 85), "ph": (5.0, 6.5)},
    "Corn":       {"temp": (18, 32), "hum": (50, 80), "ph": (5.8, 7.0)},
    "Apple":      {"temp": (15, 24), "hum": (50, 80), "ph": (6.0, 7.0)},
    "Grape":      {"temp": (15, 30), "hum": (40, 70), "ph": (5.5, 6.8)},
    "Pepper":     {"temp": (20, 30), "hum": (50, 80), "ph": (6.0, 6.8)},
    "Strawberry": {"temp": (15, 26), "hum": (60, 80), "ph": (5.5, 6.5)},
    "Cherry":     {"temp": (15, 25), "hum": (50, 75), "ph": (6.0, 7.0)},
    "Peach":      {"temp": (15, 28), "hum": (50, 75), "ph": (6.0, 7.0)},
    "Soybean":    {"temp": (20, 30), "hum": (50, 80), "ph": (6.0, 7.0)},
    "Orange":     {"temp": (15, 30), "hum": (50, 80), "ph": (5.5, 7.0)},
    "Squash":     {"temp": (18, 30), "hum": (50, 75), "ph": (6.0, 7.0)},
    "Blueberry":  {"temp": (15, 25), "hum": (55, 80), "ph": (4.5, 5.5)},
    "Raspberry":  {"temp": (15, 25), "hum": (55, 80), "ph": (5.5, 6.5)},
    "Rice":       {"temp": (22, 32), "hum": (70, 90), "ph": (5.5, 6.5)},
}


def crop_key(name):
    # "Corn_(maize)" -> "Corn", "Pepper,_bell" -> "Pepper"
    return name.split("_")[0].split(",")[0].split("(")[0].strip().title()


def stress(value, lo, hi):
    # 0 = inside the ideal range, 1 = far outside it
    if lo <= value <= hi:
        return 0.0
    gap = (lo - value) if value < lo else (value - hi)
    return min(1.0, gap / (max(hi - lo, 1) * 0.8))


def estimate_risk(crop, severity, temp, humidity, ph=None):
    key = crop_key(crop)
    r = REQ.get(key)
    parts = []
    if r:
        parts.append((stress(temp, *r["temp"]), 0.4))
        parts.append((stress(humidity, *r["hum"]), 0.3))
        if ph is not None:
            parts.append((stress(ph, *r["ph"]), 0.3))
    total_w = sum(w for _, w in parts) or 1
    env = sum(s * w for s, w in parts) / total_w

    loss = 0.6 * severity + 15 * env          # estimated yield loss, percent
    loss = min(loss, 90)
    low, high = round(loss * 0.75), round(loss * 1.25)
    level = "Low" if loss < 10 else "Medium" if loss < 25 else "High"
    return {
        "yield_risk": level,
        "yield_loss": [low, high],
        "environment_stress": round(env * 100),
        "soil_used": ph is not None,
    }