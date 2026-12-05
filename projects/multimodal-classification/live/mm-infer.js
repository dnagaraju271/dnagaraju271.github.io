/* In-browser inference for the seven-class multimodal classifier.
 *
 * The shared EfficientNetB0 encoder runs with ONNX Runtime (Web or Node).
 * Everything after it is plain JavaScript using the exported weights, and
 * reproduces the Keras layers exactly:
 *   - TextVectorization("lower_and_strip_punctuation", 60 tokens)
 *   - tf.image.resize(..., antialias=True) bilinear resampling to 224 x 224
 *   - Embedding, Bidirectional GRU (reset_after=True, masked padding), Dense,
 *     BatchNormalization (inference), sigmoid outputs.
 * Generated alongside scripts/export_browser.py.
 */
const STRIP = /[!"#$%&()\*\+,\-\.\/:;<=>?@\[\\\]^_`{|}~']/g;

export function standardize(text) {
  // TextVectorization lowers ASCII letters only, then strips punctuation.
  return String(text).replace(/[A-Z]/g, c => c.toLowerCase()).replace(STRIP, "");
}

export function tokenize(text, index, length = 60) {
  const out = new Int32Array(length);
  const words = standardize(text).split(/\s+/).filter(Boolean);
  for (let i = 0; i < Math.min(words.length, length); i++) out[i] = index.get(words[i]) ?? 1;
  return out;
}

/* tf.image.resize(antialias=True, method="bilinear"): separable triangle filter,
 * kernel widened by the downscale factor, half-pixel sample centres. */
function weightsFor(inSize, outSize) {
  const scale = outSize / inSize, inv = 1 / scale, kScale = Math.max(inv, 1), radius = kScale;
  const starts = new Int32Array(outSize), spans = [], weights = [];
  for (let x = 0; x < outSize; x++) {
    const centre = (x + 0.5) * inv;
    const lo = Math.max(0, Math.floor(centre - radius + 0.5)), hi = Math.min(inSize, Math.ceil(centre + radius - 0.5));
    const w = []; let total = 0;
    for (let j = lo; j < hi; j++) {
      const v = Math.max(0, 1 - Math.abs((j + 0.5 - centre) / kScale));
      w.push(v); total += v;
    }
    starts[x] = lo; spans.push(w.length); weights.push(Float64Array.from(w, v => total > 0 ? v / total : 0));
  }
  return { starts, spans, weights };
}

export function resizeRGB(rgb, width, height, channelsIn = 3, size = 224) {
  const H = weightsFor(width, size), V = weightsFor(height, size);
  const tmp = new Float64Array(height * size * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < size; x++) {
      const s = H.starts[x], w = H.weights[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) {
        const p = (y * width + s + k) * channelsIn;
        r += w[k] * rgb[p]; g += w[k] * rgb[p + 1]; b += w[k] * rgb[p + 2];
      }
      const q = (y * size + x) * 3; tmp[q] = r; tmp[q + 1] = g; tmp[q + 2] = b;
    }
  }
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const s = V.starts[y], w = V.weights[y];
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) {
        const p = ((s + k) * size + x) * 3;
        r += w[k] * tmp[p]; g += w[k] * tmp[p + 1]; b += w[k] * tmp[p + 2];
      }
      const q = (y * size + x) * 3; out[q] = r; out[q + 1] = g; out[q + 2] = b;
    }
  }
  return out;
}

/* ---- small dense-layer maths ---- */
function dense(x, t, relu) {
  const [inSize, outSize] = t.kernel.shape, k = t.kernel.data, b = t.bias.data, y = new Float32Array(outSize);
  for (let o = 0; o < outSize; o++) y[o] = b[o];
  for (let i = 0; i < inSize; i++) {
    const xi = x[i]; if (xi === 0) continue;
    const row = i * outSize;
    for (let o = 0; o < outSize; o++) y[o] += xi * k[row + o];
  }
  if (relu) for (let o = 0; o < outSize; o++) if (y[o] < 0) y[o] = 0;
  return y;
}
const sigmoid = v => 1 / (1 + Math.exp(-v));

function gruFinalState(tokens, embedding, cell, backwards) {
  const d = embedding.shape[1], units = cell.recurrent.shape[0], three = 3 * units;
  const K = cell.kernel.data, R = cell.recurrent.data, B = cell.bias.data;
  let h = new Float32Array(units);
  const order = [...tokens.keys()]; if (backwards) order.reverse();
  for (const t of order) {
    const token = tokens[t]; if (token === 0) continue;  // masked padding keeps the state
    const x = embedding.data.subarray(token * d, token * d + d);
    const xi = new Float32Array(three), hr = new Float32Array(three);
    for (let j = 0; j < three; j++) { xi[j] = B[j]; hr[j] = B[three + j]; }
    for (let i = 0; i < d; i++) { const v = x[i], row = i * three; for (let j = 0; j < three; j++) xi[j] += v * K[row + j]; }
    for (let i = 0; i < units; i++) { const v = h[i], row = i * three; for (let j = 0; j < three; j++) hr[j] += v * R[row + j]; }
    const next = new Float32Array(units);
    for (let u = 0; u < units; u++) {
      const z = sigmoid(xi[u] + hr[u]);
      const r = sigmoid(xi[units + u] + hr[units + u]);
      const cand = Math.tanh(xi[2 * units + u] + r * hr[2 * units + u]);
      next[u] = z * h[u] + (1 - z) * cand;
    }
    h = next;
  }
  return h;
}

function textFeatures(tokens, W, p) {
  const f = gruFinalState(tokens, W[`${p}.embedding`], {
    kernel: W[`${p}.gru_forward.kernel`], recurrent: W[`${p}.gru_forward.recurrent`], bias: W[`${p}.gru_forward.bias`] }, false);
  const b = gruFinalState(tokens, W[`${p}.embedding`], {
    kernel: W[`${p}.gru_backward.kernel`], recurrent: W[`${p}.gru_backward.recurrent`], bias: W[`${p}.gru_backward.bias`] }, true);
  const both = new Float32Array(f.length + b.length); both.set(f); both.set(b, f.length);
  return dense(both, layer(W, `${p}.text_projection`), true);
}
const layer = (W, p) => ({ kernel: W[`${p}.kernel`], bias: W[`${p}.bias`] });
const probs = logits => Array.from(logits, sigmoid);

export function imageHead(features, W) {
  return probs(dense(dense(features, layer(W, "image.image_projection"), true), layer(W, "image.class_logits"), false));
}
export function textHead(tokens, W) {
  return probs(dense(textFeatures(tokens, W, "text"), layer(W, "text.class_logits"), false));
}
export function fusionHead(features, tokens, W, fusionLayers) {
  const img = dense(features, layer(W, "fusion.image_projection"), true);
  const txt = textFeatures(tokens, W, "fusion");
  let x = new Float32Array(img.length + txt.length); x.set(img); x.set(txt, img.length);
  fusionLayers.forEach((name, i) => {
    x = dense(x, layer(W, `fusion.${name}`), true);
    if (i === 0) {
      const s = W["fusion.batchnorm.scale"].data, t = W["fusion.batchnorm.shift"].data;
      for (let j = 0; j < x.length; j++) x[j] = x[j] * s[j] + t[j];
    }
  });
  return probs(dense(x, layer(W, "fusion.class_logits"), false));
}

/* ---- loading ---- */
export function parseWeights(manifest, buffer) {
  const W = {};
  for (const [name, t] of Object.entries(manifest.tensors)) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    W[name] = { shape: t.shape, data: new Float32Array(buffer, t.offset, n) };
  }
  return W;
}

export async function createClassifier(ort, files) {
  // files: { encoder: ArrayBuffer|path, manifest: object, heads: ArrayBuffer, vocab: string[] }
  // Severity 3 = errors only: hides harmless graph-optimisation notices.
  const session = await ort.InferenceSession.create(files.encoder, { logSeverityLevel: 3 });
  const W = parseWeights(files.manifest, files.heads);
  const index = new Map(files.vocab.map((w, i) => [w, i]));
  const classes = files.manifest.classes, length = files.manifest.sequence_length;
  const rank = p => classes.map((c, i) => ({ class: c, probability: p[i] })).sort((a, b) => b.probability - a.probability);
  const format = p => { const ranked = rank(p); return { predicted_labels: ranked.filter(r => r.probability >= 0.5).map(r => r.class), ranked_classes: ranked, threshold: 0.5 }; };
  return {
    classes,
    tokenize: text => tokenize(text, index, length),
    async encode(pixels) {
      const out = await session.run({ pixels: new ort.Tensor("float32", pixels, [1, 224, 224, 3]) });
      return out.features.data;
    },
    async classify(pixels, caption) {
      const features = await this.encode(pixels);
      const results = { image_only: format(imageHead(features, W)) };
      const text = (caption || "").trim();
      if (text) {
        const tokens = this.tokenize(text);
        results.text_only = format(textHead(tokens, W));
        results.multimodal = format(fusionHead(features, tokens, W, files.manifest.fusion_layers));
      }
      return { results, classes, prediction_mode: text ? "image_plus_caption" : "image_only" };
    },
  };
}
