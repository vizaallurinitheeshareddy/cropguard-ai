ort.env.wasm.numThreads = 1;

const REQ = {
  Tomato: { temp: [18, 30], hum: [50, 80], ph: [6.0, 6.8] },
  Potato: { temp: [15, 24], hum: [60, 85], ph: [5.0, 6.5] },
  Corn: { temp: [18, 32], hum: [50, 80], ph: [5.8, 7.0] },
  Apple: { temp: [15, 24], hum: [50, 80], ph: [6.0, 7.0] },
  Grape: { temp: [15, 30], hum: [40, 70], ph: [5.5, 6.8] },
  Pepper: { temp: [20, 30], hum: [50, 80], ph: [6.0, 6.8] },
  Strawberry: { temp: [15, 26], hum: [60, 80], ph: [5.5, 6.5] },
  Cherry: { temp: [15, 25], hum: [50, 75], ph: [6.0, 7.0] },
  Peach: { temp: [15, 28], hum: [50, 75], ph: [6.0, 7.0] },
  Soybean: { temp: [20, 30], hum: [50, 80], ph: [6.0, 7.0] },
  Orange: { temp: [15, 30], hum: [50, 80], ph: [5.5, 7.0] },
  Squash: { temp: [18, 30], hum: [50, 75], ph: [6.0, 7.0] },
  Blueberry: { temp: [15, 25], hum: [55, 80], ph: [4.5, 5.5] },
  Raspberry: { temp: [15, 25], hum: [55, 80], ph: [5.5, 6.5] },
  Rice: { temp: [22, 32], hum: [70, 90], ph: [5.5, 6.5] }
};

let session = null;
let classNames = null;

function cropKey(n) {
  const k = n.split("_")[0].split(",")[0].split("(")[0].trim();
  return k.charAt(0).toUpperCase() + k.slice(1).toLowerCase();
}

async function loadModel() {
  if (session) return;
  classNames = await (await fetch("class_names.json")).json();
  session = await ort.InferenceSession.create("disease_infer.onnx", { executionProviders: ["wasm"] });
}

function loadImage(file) {
  return new Promise(function (ok, no) {
    const im = new Image();
    im.onload = function () { ok(im); };
    im.onerror = function () { no(new Error("Could not read this image. Try a JPG or PNG.")); };
    im.src = URL.createObjectURL(file);
  });
}

async function classify(img) {
  const c = document.createElement("canvas");
  c.width = 224;
  c.height = 224;
  const cx = c.getContext("2d");
  cx.drawImage(img, 0, 0, 224, 224);
  const d = cx.getImageData(0, 0, 224, 224).data;
  const t = new Float32Array(224 * 224 * 3);
  let j = 0;
  for (let i = 0; d.length > i; i += 4) {
    t[j++] = d[i];
    t[j++] = d[i + 1];
    t[j++] = d[i + 2];
  }
  const feeds = {};
  feeds[session.inputNames[0]] = new ort.Tensor("float32", t, [1, 224, 224, 3]);
  const out = await session.run(feeds);
  let p = Array.from(out[session.outputNames[0]].data);
  const s = p.reduce(function (a, b) { return a + b; }, 0);
  if (Math.abs(s - 1) > 0.01) {
    const m = Math.max.apply(null, p);
    const e = p.map(function (v) { return Math.exp(v - m); });
    const z = e.reduce(function (a, b) { return a + b; }, 0);
    p = e.map(function (v) { return v / z; });
  }
  let bi = 0;
  for (let i = 1; p.length > i; i++) {
    if (p[i] > p[bi]) bi = i;
  }
  return { label: classNames[bi], conf: p[bi] * 100 };
}

async function getWeather(loc) {
  const d = { temp: 28, humidity: 70, rain: 0, live: false };
  if (!loc) return d;
  try {
    const url = "https://api.open-meteo.com/v1/forecast?latitude=" + loc.latitude + "&longitude=" + loc.longitude + "&current=temperature_2m,relative_humidity_2m,precipitation";
    const r = await fetch(url);
    const c = (await r.json()).current;
    return { temp: Math.round(c.temperature_2m), humidity: Math.round(c.relative_humidity_2m), rain: c.precipitation, live: true };
  } catch (e) {
    return d;
  }
}

function stress(v, lo, hi) {
  if (v >= lo && hi >= v) return 0;
  const gap = lo > v ? lo - v : v - hi;
  return Math.min(1, gap / (Math.max(hi - lo, 1) * 0.8));
}

function estimateRisk(crop, sev, t, hum, ph) {
  const r = REQ[cropKey(crop)];
  const parts = [];
  if (r) {
    parts.push([stress(t, r.temp[0], r.temp[1]), 0.4]);
    parts.push([stress(hum, r.hum[0], r.hum[1]), 0.3]);
    if (ph !== null) parts.push([stress(ph, r.ph[0], r.ph[1]), 0.3]);
  }
  let tw = 0;
  let env = 0;
  parts.forEach(function (p) { tw += p[1]; env += p[0] * p[1]; });
  if (tw === 0) tw = 1;
  env = env / tw;
  const loss = Math.min(0.6 * sev + 15 * env, 90);
  const level = 10 > loss ? "Low" : (25 > loss ? "Medium" : "High");
  return { level: level, loss: [Math.round(loss * 0.75), Math.round(loss * 1.25)] };
}
// END A