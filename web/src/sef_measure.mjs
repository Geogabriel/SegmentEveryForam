// SEF's outlines and measurements in JavaScript, following segmenteveryforam
// (predict_with_box_prompts, Grain.measure, get_summary, get_foram_morphometrics, touches_edge).

// Outline of one 4-connected mask {x, y, w, h, data} as rasterio.features.shapes traces it:
// pixel-edge corners in image coordinates (pixel centres at integers), starting at the top-left
// corner of the first pixel in reading order and walking down its left side; corners only where
// the outline turns; closed (last point = first). Holes are not followed.
export function traceRing(m) {
  const { w, h, data } = m;
  const at = (c, r) => c >= 0 && r >= 0 && c < w && r < h && data[r * w + c] === 1;
  let start = -1;
  for (let i = 0; i < data.length; i++) if (data[i]) { start = i; break; }
  if (start < 0) return [];
  const r0 = (start / w) | 0, c0 = start - r0 * w;
  // Walk on pixel corners (cx, cy) = corner at the top-left of pixel (cx, cy). Directions: 0 down, 1 right, 2 up, 3 left.
  // Moving with the mask on the walker's left: down the left side of a pixel has the pixel to the east.
  const DX = [0, 1, 0, -1], DY = [1, 0, -1, 0];
  // Pixel to the left / right ahead of the walker at corner (cx, cy) heading d.
  const aheadLeft = (cx, cy, d) => d === 0 ? at(cx, cy) : d === 1 ? at(cx, cy - 1) : d === 2 ? at(cx - 1, cy - 1) : at(cx - 1, cy);
  const aheadRight = (cx, cy, d) => d === 0 ? at(cx - 1, cy) : d === 1 ? at(cx, cy) : d === 2 ? at(cx, cy - 1) : at(cx - 1, cy - 1);
  const ring = [];
  let cx = c0, cy = r0, d = 0;
  const sx = cx, sy = cy;
  ring.push([cx, cy]);
  for (let guard = 0; guard < 4 * (w + 2) * (h + 2) + 8; guard++) {
    cx += DX[d]; cy += DY[d];
    // At the new corner, choose the next direction: keep the mask on the left (4-connected).
    const L = aheadLeft(cx, cy, d), R = aheadRight(cx, cy, d);
    let nd;
    if (!L) nd = (d + 1) % 4;            // turn left around the mask pixel
    else if (R) nd = (d + 3) % 4;        // blocked ahead: turn right
    else nd = d;                          // straight on
    if (cx === sx && cy === sy) break;
    if (nd !== d) ring.push([cx, cy]);
    d = nd;
  }
  ring.push([sx, sy]);
  return ring.map(([x, y]) => [x + m.x - 0.5, y + m.y - 0.5]);
}

// Area, centroid and second moments of the outline (measure_polygon): orientation made counter-clockwise
// in the shoelace sense, as shapely's normalize().reverse() does.
export function measurePolygon(ring) {
  let pts = ring.slice(0, -1);
  let s = 0;
  for (let i = 0; i < pts.length; i++) { const [x, y] = pts[i], [x2, y2] = pts[(i + 1) % pts.length]; s += x * y2 - x2 * y; }
  if (s < 0) pts = pts.slice().reverse();
  let A = 0, cxs = 0, cys = 0, ixx = 0, iyy = 0, ixy = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x, y] = pts[i], [xn, yn] = pts[(i + 1) % pts.length], c = x * yn - xn * y;
    A += c; cxs += (x + xn) * c; cys += (y + yn) * c;
    ixx += (y * y + y * yn + yn * yn) * c; iyy += (x * x + x * xn + xn * xn) * c;
    ixy += (x * yn + 2 * x * y + 2 * xn * yn + xn * y) * c;
  }
  A *= 0.5;
  const Cx = cxs / (6 * A), Cy = cys / (6 * A);
  return { area: Math.abs(A), centroid: [Cy, Cx], Ixx: Math.abs(ixx / 12 - A * Cy * Cy),
    Iyy: Math.abs(iyy / 12 - A * Cx * Cx), Ixy: ixy / 24 - A * Cx * Cy };
}

export function measureEllipse({ area, Ixx, Iyy, Ixy }) {
  const theta = 0.5 * Math.atan2(2 * Ixy, Ixx - Iyy);
  const common = Math.sqrt(((Ixx - Iyy) / 2) ** 2 + Ixy ** 2);
  return { orientation: theta, major_axis_length: 4 * Math.sqrt(((Ixx + Iyy) / 2 + common) / area),
    minor_axis_length: 4 * Math.sqrt(((Ixx + Iyy) / 2 - common) / area) };
}

// Perimeter without the pixel steps (measure_perimeter): resampled every pixel, smoothed with a Gaussian of sigma px.
export function measurePerimeter(ring, sigma = 2) {
  const n = ring.length;
  const steps = new Float64Array(n - 1);
  let length = 0;
  for (let i = 0; i < n - 1; i++) { steps[i] = Math.hypot(ring[i + 1][0] - ring[i][0], ring[i + 1][1] - ring[i][1]); length += steps[i]; }
  if (sigma <= 0 || length < 8 * sigma) return length;
  const dist = new Float64Array(n); for (let i = 1; i < n; i++) dist[i] = dist[i - 1] + steps[i - 1];
  const count = Math.max(Math.round(length), 16);
  const px = new Float64Array(count), py = new Float64Array(count);
  let k = 0;
  for (let j = 0; j < count; j++) { // np.interp on the cumulative distance
    const t = j * (length / count); // as np.linspace(0, length, count, endpoint=False)
    while (k < n - 2 && dist[k + 1] < t) k++;
    const span = dist[k + 1] - dist[k], f = span > 0 ? (t - dist[k]) / span : 0;
    px[j] = ring[k][0] + f * (ring[k + 1][0] - ring[k][0]); py[j] = ring[k][1] + f * (ring[k + 1][1] - ring[k][1]);
  }
  const reach = Math.ceil(3 * sigma), w = [];
  let tw = 0;
  for (let o = -reach; o <= reach; o++) { const v = Math.exp(-(o * o) / (2 * sigma * sigma)); w.push(v); tw += v; }
  for (let i = 0; i < w.length; i++) w[i] /= tw;
  const sxs = new Float64Array(count), sys = new Float64Array(count);
  for (let j = 0; j < count; j++) {
    let a = 0, b = 0;
    for (let o = -reach; o <= reach; o++) { // np.convolve(..., mode="valid") on the wrapped samples
      const idx = (((j - o) % count) + count) % count, wt = w[o + reach];
      a += wt * px[idx]; b += wt * py[idx];
    }
    sxs[j] = a; sys[j] = b;
  }
  let p = 0;
  for (let j = 0; j < count; j++) { const q = (j + 1) % count; p += Math.hypot(sxs[q] - sxs[j], sys[q] - sys[j]); }
  return p;
}

function convexHull(points) {
  const pts = points.slice(0, -1).map((p) => [p[0], p[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
  for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

// Caliper (Feret) diameters on the convex hull (measure_feret).
export function measureFeret(ring) {
  const hull = convexHull(ring);
  if (hull.length < 3) return { max_feret_length: 0, min_feret_length: 0 };
  let maxF = 0;
  for (let i = 0; i < hull.length; i++) for (let j = 0; j < hull.length; j++)
    maxF = Math.max(maxF, Math.hypot(hull[i][0] - hull[j][0], hull[i][1] - hull[j][1]));
  let minF = Infinity;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length], ex = b[0] - a[0], ey = b[1] - a[1], len = Math.hypot(ex, ey);
    if (!(len > 0)) continue;
    const nx = -ey / len, ny = ex / len, base = a[0] * nx + a[1] * ny;
    let far = 0;
    for (const p of hull) far = Math.max(far, Math.abs(p[0] * nx + p[1] * ny - base));
    minF = Math.min(minF, far);
  }
  return { max_feret_length: maxF, min_feret_length: minF };
}

export function touchesEdge(ring, width, height, margin = 2) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of ring) { if (x < x0) x0 = x; if (y < y0) y0 = y; if (x > x1) x1 = x; if (y > y1) y1 = y; }
  return x0 <= margin || y0 <= margin || x1 >= width - 1 - margin || y1 >= height - 1 - margin;
}

// One row of foram_data.csv for each outline, as the desktop app's export writes it.
export const COLUMNS = ["image_id", "sample_id", "species", "depth_ccsf", "Age_Ma", "foram_id", "area_mm2", "perimeter_mm",
  "major_diameter_mm", "minor_diameter_mm", "max_feret_diameter_mm", "min_feret_diameter_mm", "orientation_rad",
  "aspect_ratio", "elongation", "roundness", "equivalent_diameter_mm", "circularity", "perimeter_area_ratio",
  "orientation_deg", "centroid_y_px", "centroid_x_px", "touches_edge"];

export function foramRows(rings, pixelsPerMeter, metadata, width, height) {
  return rings.map((ring, i) => {
    const poly = measurePolygon(ring), ell = measureEllipse(poly), fer = measureFeret(ring), per = measurePerimeter(ring);
    const m = pixelsPerMeter;
    const area = (poly.area / (m * m)) * 1e6, perimeter = (per / m) * 1000;
    const major = (ell.major_axis_length / m) * 1000, minor = (ell.minor_axis_length / m) * 1000;
    const ratio = (a, b) => (Number.isFinite(a / b) ? a / b : NaN);
    return {
      image_id: metadata.image_id, sample_id: metadata.sample_id, species: metadata.species ?? "",
      depth_ccsf: metadata.depth_ccsf, Age_Ma: metadata.Age_Ma, foram_id: i + 1,
      area_mm2: area, perimeter_mm: perimeter, major_diameter_mm: major, minor_diameter_mm: minor,
      max_feret_diameter_mm: (fer.max_feret_length / m) * 1000, min_feret_diameter_mm: (fer.min_feret_length / m) * 1000,
      orientation_rad: ell.orientation, aspect_ratio: ratio(major, minor), elongation: 1 - ratio(minor, major),
      roundness: ratio(minor, major), equivalent_diameter_mm: Math.sqrt((4 * area) / Math.PI),
      circularity: ratio(4 * Math.PI * area, perimeter ** 2), perimeter_area_ratio: ratio(perimeter, area),
      orientation_deg: (ell.orientation * 180) / Math.PI, centroid_y_px: poly.centroid[0], centroid_x_px: poly.centroid[1],
      touches_edge: touchesEdge(ring, width, height),
    };
  });
}

// A float as Python's repr writes it (pandas' to_csv uses it): shortest round-trip digits,
// scientific notation below 1e-4 or from 1e16, and ".0" on whole numbers.
export function pyFloat(x) {
  if (Number.isNaN(x) || x === null || x === undefined) return "";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mant, expStr] = x.toExponential().split("e");
  const exp = parseInt(expStr, 10), neg = mant.startsWith("-"), digits = mant.replace("-", "").replace(".", "");
  let s;
  if (exp < -4 || exp >= 16) {
    s = digits[0] + (digits.length > 1 ? "." + digits.slice(1) : "") + "e" + (exp < 0 ? "-" : "+") + String(Math.abs(exp)).padStart(2, "0");
  } else if (exp < 0) {
    s = "0." + "0".repeat(-exp - 1) + digits;
  } else if (digits.length <= exp + 1) {
    s = digits + "0".repeat(exp + 1 - digits.length) + ".0";
  } else {
    s = digits.slice(0, exp + 1) + "." + digits.slice(exp + 1);
  }
  return (neg ? "-" : "") + s;
}

const FLOAT_COLUMNS = new Set(COLUMNS.slice(6, 22));

function csvField(v) {
  const s = String(v);
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

export function toCSV(rows, columns = COLUMNS) {
  const lines = [columns.join(",")];
  for (const row of rows) lines.push(columns.map((c) => {
    const v = row[c];
    if (FLOAT_COLUMNS.has(c)) return pyFloat(v);
    if (typeof v === "boolean") return v ? "True" : "False";
    if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) return "";
    if (typeof v === "number" && !Number.isInteger(v)) return pyFloat(v);
    return csvField(v);
  }).join(","));
  return lines.join("\n") + "\n";
}
