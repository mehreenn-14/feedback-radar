/**
 * Feedback Radar — Web Worker running quantized ONNX models via Transformers.js.
 *
 * Models are downloaded ONCE (cached in browser Cache API) and loaded ONCE per session:
 *   - Sentiment:  Xenova/distilbert-base-uncased-finetuned-sst-2-english (q8, ~65.1 MB)
 *   - Embeddings: Xenova/all-MiniLM-L6-v2 (q8, ~22.6 MB)
 *
 * Ports the Python pipeline faithfully from shared space/themes.json:
 *   - 256-token head+tail truncation (127 start + 127 end + 2 special tokens)
 *   - DistilBERT neutral confidence cutoff (max_prob < 0.75 -> "neutral")
 *   - Sentence-level theme matching (>= 0.45 std, hybrid contextual keyword + >= 0.15 for delivery,
 *     and wait-staff masking to "staff" for wait-time scoring only)
 */

import {
  env,
  AutoTokenizer,
  AutoModelForSequenceClassification,
  pipeline,
  Tensor,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

env.allowLocalModels = false;
env.useBrowserCache = true;

let cfg = null;
let sentTokenizer = null;
let sentModel = null;
let embedder = null;
let themeEmbeddings = null; // Array<Float32Array> of length 7
let deliveryRegex = null;
let waitMaskRegex = null;
let waitMaskReplacement = "staff";
const sentenceEmbCache = new Map();
const MAX_SENT_CACHE = 50000;

const SENT_SPLIT_RE = /(?<=[.!?])\s+|\n+/;
const ALPHA_RE = /[A-Za-z]/g;

function formatEta(seconds) {
  const secs = Math.max(0, Math.round(seconds));
  if (secs < 60) return `~${secs}s left`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `~${mins}m ${String(rem).padStart(2, "0")}s left`;
}

function splitSentences(text) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const parts = clean.split(SENT_SPLIT_RE).map((p) => p.trim()).filter(Boolean);
  const kept = parts.filter((p) => p.length >= 4 && (p.match(ALPHA_RE) || []).length >= 2);
  return kept.length > 0 ? kept : [clean];
}

function maskWaitStaff(sentence) {
  return String(sentence).replace(waitMaskRegex, waitMaskReplacement).replace(/\s+/g, " ").trim();
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function softmax2(a, b) {
  const m = Math.max(a, b);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const denom = ea + eb;
  return [ea / denom, eb / denom];
}

async function ensureModelsLoaded(sharedConfig) {
  if (sentModel && embedder && themeEmbeddings) {
    return { alreadyLoaded: true, firstLoadMs: 0, downloadedBytes: 0 };
  }

  cfg = sharedConfig;
  deliveryRegex = new RegExp(cfg.delivery_rules.contextual_regex, "i");
  const sortedMaskWords = [...cfg.wait_time_mask.words].sort((a, b) => b.length - a.length);
  const escapedMask = sortedMaskWords.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+"));
  waitMaskRegex = new RegExp(`\\b(?:${escapedMask.join("|")})\\b`, "gi");
  waitMaskReplacement = cfg.wait_time_mask.replacement || "staff";

  const t0 = performance.now();
  const fileSizes = new Map();
  const expectedTotalBytes =
    ((cfg.models.sentiment_size_mb || 65.1) + (cfg.models.embeddings_size_mb || 22.6)) * 1024 * 1024;
  let lastPost = 0;

  function makeProgressCallback(stageLabel) {
    return (ev) => {
      if (!ev || !ev.file) return;
      if (typeof ev.loaded === "number" && typeof ev.total === "number" && ev.total > 0) {
        fileSizes.set(`${stageLabel}:${ev.file}`, { loaded: ev.loaded, total: ev.total });
      } else if (ev.status === "done") {
        const key = `${stageLabel}:${ev.file}`;
        const prev = fileSizes.get(key);
        if (prev) fileSizes.set(key, { loaded: prev.total, total: prev.total });
      }
      const now = performance.now();
      if (now - lastPost < 120 && ev.status !== "done") return;
      lastPost = now;

      let loadedBytes = 0;
      let seenTotalBytes = 0;
      for (const item of fileSizes.values()) {
        loadedBytes += item.loaded;
        seenTotalBytes += item.total;
      }
      const denom = Math.max(seenTotalBytes, expectedTotalBytes);
      const pct = denom > 0 ? Math.min(99, (loadedBytes / denom) * 100) : 0;
      self.postMessage({
        type: "download_progress",
        stage: stageLabel,
        file: ev.file,
        loadedBytes,
        totalBytes: denom,
        percent: pct,
      });
    };
  }

  self.postMessage({
    type: "download_progress",
    stage: "Loading sentiment model (one-time browser download)",
    file: "",
    loadedBytes: 0,
    totalBytes: 0,
    percent: 2,
  });

  sentTokenizer = await AutoTokenizer.from_pretrained(cfg.models.sentiment_onnx, {
    progress_callback: makeProgressCallback("Sentiment model"),
  });
  sentModel = await AutoModelForSequenceClassification.from_pretrained(cfg.models.sentiment_onnx, {
    dtype: cfg.models.sentiment_dtype,
    progress_callback: makeProgressCallback("Sentiment model"),
  });

  embedder = await pipeline("feature-extraction", cfg.models.embeddings_onnx, {
    dtype: cfg.models.embeddings_dtype,
    progress_callback: makeProgressCallback("Theme embeddings model"),
  });

  // Pre-embed the 7 theme descriptions once
  const themeDescriptions = cfg.themes.map((t) => t.description);
  const rawThemeOut = await embedder(themeDescriptions, { pooling: "mean", normalize: true });
  const dim = rawThemeOut.dims[rawThemeOut.dims.length - 1];
  themeEmbeddings = [];
  for (let i = 0; i < themeDescriptions.length; i++) {
    themeEmbeddings.push(rawThemeOut.data.slice(i * dim, (i + 1) * dim));
  }

  let downloadedBytes = 0;
  for (const item of fileSizes.values()) downloadedBytes += item.total;
  const firstLoadMs = performance.now() - t0;

  self.postMessage({
    type: "models_ready",
    firstLoadMs,
    downloadedBytes,
  });

  return { alreadyLoaded: false, firstLoadMs, downloadedBytes };
}

function buildHeadTailBatchTensors(batchTexts, maxLength) {
  const clsId = sentTokenizer.cls_token_id ?? 101;
  const sepId = sentTokenizer.sep_token_id ?? 102;
  const padId = sentTokenizer.pad_token_id ?? 0;

  const contentLimit = Math.max(2, maxLength - 2);
  const headLen = Math.floor(contentLimit / 2);
  const tailLen = contentLimit - headLen;

  const sequences = [];
  let maxSeq = 0;
  for (const text of batchTexts) {
    let ids = sentTokenizer.encode(text, { add_special_tokens: false });
    if (ids.length > contentLimit) {
      ids = ids.slice(0, headLen).concat(ids.slice(-tailLen));
    }
    const seq = [clsId, ...ids, sepId];
    if (seq.length > maxSeq) maxSeq = seq.length;
    sequences.push(seq);
  }

  const batchSize = sequences.length;
  const inputIdsArr = new BigInt64Array(batchSize * maxSeq);
  const maskArr = new BigInt64Array(batchSize * maxSeq);
  const padBig = BigInt(padId);

  for (let r = 0; r < batchSize; r++) {
    const seq = sequences[r];
    const rowOffset = r * maxSeq;
    for (let c = 0; c < maxSeq; c++) {
      if (c < seq.length) {
        inputIdsArr[rowOffset + c] = BigInt(seq[c]);
        maskArr[rowOffset + c] = 1n;
      } else {
        inputIdsArr[rowOffset + c] = padBig;
        maskArr[rowOffset + c] = 0n;
      }
    }
  }

  return {
    input_ids: new Tensor("int64", inputIdsArr, [batchSize, maxSeq]),
    attention_mask: new Tensor("int64", maskArr, [batchSize, maxSeq]),
  };
}

async function runSentimentBatched(texts) {
  const total = texts.length;
  const maxLen = cfg.limits.max_token_length;
  const neutralThresh = cfg.thresholds.distilbert_neutral_threshold;
  const batchSize = 8;

  // Read label mapping dynamically from model config (SST-2: 0=NEGATIVE, 1=POSITIVE)
  const id2label = sentModel.config?.id2label || { 0: "NEGATIVE", 1: "POSITIVE" };
  const label0 = String(id2label[0] ?? id2label["0"] ?? "negative").toLowerCase();
  const negIdx = label0.includes("neg") ? 0 : 1;
  const posIdx = 1 - negIdx;

  // Length-sort reviews so batches minimize padding overhead; restore original order afterward
  const charCap = maxLen * 5;
  const order = Array.from({ length: total }, (_, i) => i).sort(
    (a, b) => Math.min(texts[a].length, charCap) - Math.min(texts[b].length, charCap)
  );
  const workWeights = order.map((i) => Math.pow(Math.max(20, Math.min(texts[i].length, charCap)), 1.25));
  const totalWork = workWeights.reduce((acc, v) => acc + v, 0);
  let workDone = 0;

  const sentiments = new Array(total);
  const confidences = new Array(total);
  const negScores = new Array(total);
  const posScores = new Array(total);

  const tStart = performance.now();

  for (let start = 0; start < total; start += batchSize) {
    const batchIndices = order.slice(start, start + batchSize);
    const batchTexts = batchIndices.map((i) => texts[i]);
    const tensors = buildHeadTailBatchTensors(batchTexts, maxLen);
    const out = await sentModel(tensors);
    const logits = out.logits.data;
    const numClasses = out.logits.dims[out.logits.dims.length - 1];

    for (let r = 0; r < batchIndices.length; r++) {
      const origIdx = batchIndices[r];
      const l0 = logits[r * numClasses];
      const l1 = logits[r * numClasses + 1];
      const probs = softmax2(l0, l1);
      const negP = probs[negIdx];
      const posP = probs[posIdx];
      const maxP = Math.max(negP, posP);

      let label;
      let conf;
      if (maxP < neutralThresh) {
        label = "neutral";
        conf = 1.0 - maxP;
      } else {
        label = posP >= negP ? "positive" : "negative";
        conf = maxP;
      }

      sentiments[origIdx] = label;
      confidences[origIdx] = Number(conf.toFixed(4));
      negScores[origIdx] = Number(negP.toFixed(4));
      posScores[origIdx] = Number(posP.toFixed(4));
    }

    for (let k = start; k < Math.min(start + batchSize, total); k++) {
      workDone += workWeights[k];
    }
    const done = Math.min(start + batchSize, total);
    const elapsedSec = (performance.now() - tStart) / 1000;
    let etaText = "";
    if (done < total) {
      if (start < 2 * batchSize || workDone <= 0) {
        etaText = " — estimating time left…";
      } else {
        const etaSec = (elapsedSec * Math.max(0, totalWork - workDone)) / workDone;
        etaText = ` — ${formatEta(etaSec)}`;
      }
    }

    self.postMessage({
      type: "analysis_progress",
      percent: 5 + 60 * (done / total),
      title: `Analyzing sentiment (${done.toLocaleString()}/${total.toLocaleString()} reviews)${etaText}`,
    });
  }

  return {
    sentiments,
    confidences,
    negScores,
    posScores,
    elapsedMs: performance.now() - tStart,
  };
}

async function encodeSentencesCached(uniqueStrings) {
  const toEncode = uniqueStrings.filter((s) => !sentenceEmbCache.has(s));
  if (toEncode.length === 0) {
    self.postMessage({
      type: "analysis_progress",
      percent: 94,
      title: `Detecting themes (${uniqueStrings.length.toLocaleString()} cached sentences)`,
    });
    return;
  }

  if (sentenceEmbCache.size + toEncode.length > MAX_SENT_CACHE) {
    sentenceEmbCache.clear();
  }

  const batchSize = 32;
  const charCap = 512;
  const total = toEncode.length;
  const order = Array.from({ length: total }, (_, i) => i).sort(
    (a, b) => Math.min(toEncode[a].length, charCap) - Math.min(toEncode[b].length, charCap)
  );
  const workWeights = order.map((i) => Math.pow(Math.max(15, Math.min(toEncode[i].length, charCap)), 1.15));
  const totalWork = workWeights.reduce((acc, v) => acc + v, 0);
  let workDone = 0;
  const tStart = performance.now();

  for (let start = 0; start < total; start += batchSize) {
    const batchIdx = order.slice(start, start + batchSize);
    const batchTexts = batchIdx.map((i) => toEncode[i]);
    const out = await embedder(batchTexts, { pooling: "mean", normalize: true });
    const dim = out.dims[out.dims.length - 1];
    for (let r = 0; r < batchTexts.length; r++) {
      sentenceEmbCache.set(batchTexts[r], out.data.slice(r * dim, (r + 1) * dim));
    }

    for (let k = start; k < Math.min(start + batchSize, total); k++) {
      workDone += workWeights[k];
    }
    const done = Math.min(start + batchSize, total);
    const elapsedSec = (performance.now() - tStart) / 1000;
    let etaText = "";
    if (done < total) {
      if (start === 0 || workDone <= 0) {
        etaText = " — estimating time left…";
      } else {
        const etaSec = (elapsedSec * Math.max(0, totalWork - workDone)) / workDone;
        etaText = ` — ${formatEta(etaSec)}`;
      }
    }

    self.postMessage({
      type: "analysis_progress",
      percent: 65 + 30 * (done / total),
      title: `Detecting themes (${done.toLocaleString()}/${total.toLocaleString()} sentences)${etaText}`,
    });
  }
}

async function runThemesSentenceLevel(texts) {
  const tStart = performance.now();
  const nReviews = texts.length;
  const themeKeys = cfg.themes.map((t) => t.key);
  const nThemes = themeKeys.length;
  const delivCol = themeKeys.indexOf("delivery");
  const waitCol = themeKeys.indexOf("wait time");
  const stdThresh = cfg.thresholds.sentence_level_threshold;
  const delivThresh = cfg.thresholds.delivery_hybrid_threshold;

  const reviewSentences = texts.map((t) => splitSentences(t));
  const uniqueSet = new Set();
  const waitMaskedMap = new Map();

  for (const sents of reviewSentences) {
    for (const s of sents) {
      uniqueSet.add(s);
      waitMaskRegex.lastIndex = 0;
      if (waitMaskRegex.test(s) && !waitMaskedMap.has(s)) {
        waitMaskedMap.set(s, maskWaitStaff(s));
      }
    }
  }

  const allNeeded = Array.from(new Set([...uniqueSet, ...waitMaskedMap.values()]));
  await encodeSentencesCached(allNeeded);

  // Score every unique sentence once against all 7 themes
  const uniqueSimMap = new Map();
  for (const s of uniqueSet) {
    const emb = sentenceEmbCache.get(s);
    const sims = new Float32Array(nThemes);
    for (let t = 0; t < nThemes; t++) {
      sims[t] = dot(emb, themeEmbeddings[t]);
    }
    // Wait-time masking override
    if (waitMaskedMap.has(s) && waitCol >= 0) {
      const mEmb = sentenceEmbCache.get(waitMaskedMap.get(s));
      sims[waitCol] = dot(mEmb, themeEmbeddings[waitCol]);
    }
    // Hybrid delivery contextual keyword gate
    if (delivCol >= 0) {
      deliveryRegex.lastIndex = 0;
      if (!deliveryRegex.test(s)) {
        sims[delivCol] = -1.0;
      }
    }
    uniqueSimMap.set(s, sims);
  }

  const assignedThemes = new Array(nReviews);
  const triggerSentences = new Array(nReviews); // per-review map { themeKey: bestTriggerSentence }

  for (let i = 0; i < nReviews; i++) {
    const sents = reviewSentences[i];
    const maxSims = new Float32Array(nThemes).fill(-2.0);
    const bestSent = new Array(nThemes).fill("");

    for (const s of sents) {
      const sims = uniqueSimMap.get(s);
      for (let t = 0; t < nThemes; t++) {
        if (sims[t] > maxSims[t]) {
          maxSims[t] = sims[t];
          bestSent[t] = s;
        }
      }
    }

    const matchedIndices = [];
    const trigObj = {};
    for (let t = 0; t < nThemes; t++) {
      const cutoff = t === delivCol ? delivThresh : stdThresh;
      if (maxSims[t] >= cutoff) {
        matchedIndices.push(t);
        trigObj[themeKeys[t]] = bestSent[t];
      }
    }
    matchedIndices.sort((a, b) => maxSims[b] - maxSims[a]);
    assignedThemes[i] = matchedIndices.map((idx) => themeKeys[idx]);
    triggerSentences[i] = trigObj;
  }

  return {
    assignedThemes,
    triggerSentences,
    sentenceCount: uniqueSet.size,
    elapsedMs: performance.now() - tStart,
  };
}

self.addEventListener("message", async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "analyze") {
      const loadInfo = await ensureModelsLoaded(msg.config);
      const sentRes = await runSentimentBatched(msg.texts);
      const themeRes = await runThemesSentenceLevel(msg.texts);

      self.postMessage({
        type: "analysis_complete",
        runId: msg.runId,
        loadInfo,
        sentiments: sentRes.sentiments,
        confidences: sentRes.confidences,
        negScores: sentRes.negScores,
        posScores: sentRes.posScores,
        assignedThemes: themeRes.assignedThemes,
        triggerSentences: themeRes.triggerSentences,
        timings: {
          sentimentMs: sentRes.elapsedMs,
          themesMs: themeRes.elapsedMs,
          uniqueSentences: themeRes.sentenceCount,
        },
      });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      runId: msg.runId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
