function toHSV(r, g, b) {
  const mx = Math.max(r, g, b);
  const mn = Math.min(r, g, b);
  const df = mx - mn;
  let h = 0;
  if (df > 0) {
    if (mx === r) h = 60 * (((g - b) / df) % 6);
    else if (mx === g) h = 60 * ((b - r) / df + 2);
    else h = 60 * ((r - g) / df + 4);
    if (0 > h) h += 360;
  }
  return [h / 2, mx === 0 ? 0 : (df / mx) * 255, mx];
}

function boxBlur(d, w, h) {
  const o = new Uint8ClampedArray(d.length);
  for (let y = 0; h > y; y++) {
    for (let x = 0; w > x; x++) {
      let r = 0, g = 0, b = 0, n = 0;
      for (let dy = -1; 1 >= dy; dy++) {
        for (let dx = -1; 1 >= dx; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (0 > xx || 0 > yy || xx >= w || yy >= h) continue;
          const i = (yy * w + xx) * 4;
          r += d[i]; g += d[i + 1]; b += d[i + 2]; n++;
        }
      }
      const k = (y * w + x) * 4;
      o[k] = r / n; o[k + 1] = g / n; o[k + 2] = b / n; o[k + 3] = 255;
    }
  }
  return o;
}

function morph(m, w, h, r, dil) {
  const t = new Uint8Array(m.length);
  const o = new Uint8Array(m.length);
  for (let y = 0; h > y; y++) {
    for (let x = 0; w > x; x++) {
      let v = dil ? 0 : 1;
      for (let k = -r; r >= k; k++) {
        const xx = x + k;
        if (0 > xx || xx >= w) continue;
        const q = m[y * w + xx];
        if (dil) { if (q) { v = 1; break; } }
        else if (!q) { v = 0; break; }
      }
      t[y * w + x] = v;
    }
  }
  for (let y = 0; h > y; y++) {
    for (let x = 0; w > x; x++) {
      let v = dil ? 0 : 1;
      for (let k = -r; r >= k; k++) {
        const yy = y + k;
        if (0 > yy || yy >= h) continue;
        const q = t[yy * w + x];
        if (dil) { if (q) { v = 1; break; } }
        else if (!q) { v = 0; break; }
      }
      o[y * w + x] = v;
    }
  }
  return o;
}

function leafMask(m, w, h) {
  const N = w * h;
  const lab = new Int32Array(N);
  const sizes = [0];
  const st = [];
  let nl = 0;
  for (let i = 0; N > i; i++) {
    if (!m[i] || lab[i]) continue;
    nl++;
    let n = 0;
    st.push(i);
    lab[i] = nl;
    while (st.length > 0) {
      const p = st.pop();
      n++;
      const x = p % w;
      const y = Math.floor(p / w);
      for (let dy = -1; 1 >= dy; dy++) {
        for (let dx = -1; 1 >= dx; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (0 > xx || 0 > yy || xx >= w || yy >= h) continue;
          const q = yy * w + xx;
          if (m[q] && !lab[q]) { lab[q] = nl; st.push(q); }
        }
      }
    }
    sizes.push(n);
  }
  if (nl === 0) return null;
  let best = 1;
  for (let i = 2; nl >= i; i++) {
    if (sizes[i] > sizes[best]) best = i;
  }
  const comp = new Uint8Array(N);
  for (let i = 0; N > i; i++) {
    if (lab[i] === best) comp[i] = 1;
  }
  const bg = new Uint8Array(N);
  const s2 = [];
  function push(x, y) {
    const p = y * w + x;
    if (!comp[p] && !bg[p]) { bg[p] = 1; s2.push(p); }
  }
  for (let x = 0; w > x; x++) { push(x, 0); push(x, h - 1); }
  for (let y = 0; h > y; y++) { push(0, y); push(w - 1, y); }
  while (s2.length > 0) {
    const p = s2.pop();
    const x = p % w;
    const y = Math.floor(p / w);
    if (x > 0) push(x - 1, y);
    if (w - 1 > x) push(x + 1, y);
    if (y > 0) push(x, y - 1);
    if (h - 1 > y) push(x, y + 1);
  }
  const out = new Uint8Array(N);
  for (let i = 0; N > i; i++) out[i] = bg[i] ? 0 : 1;
  return out;
}

function sevLabel(p, healthy) {
  if (healthy || 2 > p) return "Healthy";
  if (15 > p) return "Mild";
  if (40 > p) return "Moderate";
  return "Severe";
}

function severity(img, healthy) {
  const sc = 300 / Math.max(img.naturalWidth, img.naturalHeight);
  const w = Math.max(1, Math.round(img.naturalWidth * sc));
  const h = Math.max(1, Math.round(img.naturalHeight * sc));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const cx = c.getContext("2d");
  cx.drawImage(img, 0, 0, w, h);
  const bl = boxBlur(cx.getImageData(0, 0, w, h).data, w, h);
  const N = w * h;
  const dmg = new Uint8Array(N);
  const dark = new Uint8Array(N);
  let m = new Uint8Array(N);
  for (let i = 0; N > i; i++) {
    const hsv = toHSV(bl[i * 4], bl[i * 4 + 1], bl[i * 4 + 2]);
    const H = hsv[0], S = hsv[1], V = hsv[2];
    const g = H >= 34 && 90 >= H && S >= 40 && V >= 40;
    const d = H >= 5 && 33 >= H && S >= 50 && V >= 40;
    dmg[i] = d ? 1 : 0;
    dark[i] = 70 >= V ? 1 : 0;
    m[i] = (g || d) ? 1 : 0;
  }
  for (let k = 0; 2 > k; k++) m = morph(m, w, h, 2, true);
  for (let k = 0; 2 > k; k++) m = morph(m, w, h, 2, false);
  const leaf = leafMask(m, w, h);
  if (!leaf) return null;
  let area = 0;
  for (let i = 0; N > i; i++) area += leaf[i];
  if (0.05 * N > area) return null;
  let ds = new Uint8Array(N);
  for (let i = 0; N > i; i++) ds[i] = (leaf[i] && (dmg[i] || dark[i])) ? 1 : 0;
  ds = morph(morph(ds, w, h, 1, false), w, h, 1, true);
  let cnt = 0;
  for (let i = 0; N > i; i++) cnt += ds[i];
  let pct = Math.round((cnt / area) * 1000) / 10;
  if (healthy) pct = Math.min(pct, 1.0);

  const o = cx.getImageData(0, 0, w, h);
  const od = o.data;
  for (let i = 0; N > i; i++) {
    if (ds[i]) {
      od[i * 4] = 153 + 0.4 * od[i * 4];
      od[i * 4 + 1] = 0.4 * od[i * 4 + 1];
      od[i * 4 + 2] = 0.4 * od[i * 4 + 2];
    }
  }
  for (let y = 1; h - 1 > y; y++) {
    for (let x = 1; w - 1 > x; x++) {
      const p = y * w + x;
      if (leaf[p] && (!leaf[p - 1] || !leaf[p + 1] || !leaf[p - w] || !leaf[p + w])) {
        od[p * 4] = 0; od[p * 4 + 1] = 200; od[p * 4 + 2] = 0;
      }
    }
  }
  cx.putImageData(o, 0, 0);
  return { percent: pct, label: sevLabel(pct, healthy), overlay: c.toDataURL("image/jpeg", 0.9) };
}

window.analyzeLeaf = async function (file, loc, phText) {
  await loadModel();
  const img = await loadImage(file);
  const cl = await classify(img);
  const parts = cl.label.split("___");
  const rawCrop = parts[0];
  const rawDis = parts[1] || "";
  const healthy = rawDis.toLowerCase().indexOf("healthy") >= 0;
  const sev = severity(img, healthy);
  if (!sev) throw new Error("No leaf detected. Upload a clear close-up of a single leaf.");
  const w = await getWeather(loc);
  let ph = parseFloat(phText);
  if (isNaN(ph)) ph = null;
  const risk = estimateRisk(rawCrop, sev.percent, w.temp, w.humidity, ph);
  return {
    crop: cropKey(rawCrop),
    disease: rawDis.replace(/_/g, " ").trim(),
    confidence: Math.round(cl.conf * 10) / 10,
    low_confidence: 60 > cl.conf,
    severity_percent: sev.percent,
    severity_label: sev.label,
    yield_risk: risk.level,
    yield_loss: risk.loss,
    weather: w,
    overlay: sev.overlay
  };
};
// END B