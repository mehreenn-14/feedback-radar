/**
 * Feedback Radar — Static Space main UI script (zero build step, ES module).
 * Loads shared rules from ./themes.json so browser logic never drifts from Python.
 */

const CONFIG_URL = "./themes.json";
const DEMO_CSV_URL = "./demo_150.csv";

// DOM references
const csvInput = document.getElementById("csv-input");
const dropzone = document.getElementById("dropzone");
const dropzoneTitle = document.getElementById("dropzone-title");
const dropzoneSub = document.getElementById("dropzone-sub");
const analyzeBtn = document.getElementById("analyze-btn");
const sampleBtn = document.getElementById("sample-btn");
const progressPanel = document.getElementById("progress-panel");
const progressTitle = document.getElementById("progress-title");
const progressPct = document.getElementById("progress-pct");
const progressBar = document.getElementById("progress-bar");
const progressSub = document.getElementById("progress-sub");
const errorBanner = document.getElementById("error-banner");
const resultsSection = document.getElementById("results-section");
const runNotices = document.getElementById("run-notices");
const runtimeBar = document.getElementById("runtime-bar");
const summaryParagraph = document.getElementById("summary-paragraph");
const fixTableBody = document.getElementById("fix-table-body");
const trendCard = document.getElementById("trend-card");
const trendTitle = document.getElementById("trend-title");
const noDateNote = document.getElementById("no-date-note");
const quotesList = document.getElementById("quotes-list");
const downloadBtn = document.getElementById("download-btn");

let sharedConfig = null;
let worker = null;
let selectedFile = null;
let lastExportCsv = "";
let themeChartInstance = null;
let trendChartInstance = null;
let currentRunId = 0;
let activeRunContext = null;

// Deterministic Mulberry32 PRNG (for reproducible row-cap sampling)
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleIndicesDeterministic(total, k, seed) {
  const rng = mulberry32(seed);
  const arr = Array.from({ length: total }, (_, i) => i);
  for (let i = total - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, k).sort((a, b) => a - b);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function truncateQuote(text, maxChars = 220) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  const sliced = clean.slice(0, maxChars - 1);
  const lastSpace = sliced.lastIndexOf(" ");
  return (lastSpace > 40 ? sliced.slice(0, lastSpace) : sliced) + "…";
}

function parseIsoDate(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  const isoMatch = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
  if (isoMatch) {
    const y = Number(isoMatch[1]);
    const m = Number(isoMatch[2]);
    const d = Number(isoMatch[3]);
    if (m >= 1 && m <= 12 && d >= 1 && d <= 31) {
      return `${String(y).padStart(4, "0")}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
    }
  }
  const dt = new Date(s);
  if (Number.isNaN(dt.getTime())) return null;
  const y = dt.getFullYear();
  if (y < 1990 || y > 2100) return null;
  return `${y}-${String(dt.getMonth() + 1).padStart(2, "0")}-${String(dt.getDate()).padStart(2, "0")}`;
}

function findColumn(columns, aliases) {
  const norm = new Map();
  for (const col of columns) {
    const key = String(col).trim().toLowerCase().replace(/\s+/g, "_");
    if (!norm.has(key)) norm.set(key, col);
  }
  for (const alias of aliases) {
    if (norm.has(alias)) return norm.get(alias);
  }
  return null;
}

function estimateNonEnglishRatio(texts, cfg) {
  if (!texts.length) return 0;
  const enWords = new Set(cfg.language_heuristics.english_common_words);
  const ruWords = new Set(cfg.language_heuristics.roman_urdu_markers);
  const zeroEnMinWords = cfg.language_heuristics.zero_english_min_words ?? 8;
  const nonAsciiRe = /[\u0600-\u06FF\u0750-\u077F\u0900-\u097F\u4E00-\u9FFF\u0400-\u04FF]/g;
  const wordRe = /[a-zA-Z]+(?:'[a-zA-Z]+)?/g;

  let nonEn = 0;
  for (const text of texts) {
    if (!text) continue;
    const nonAsciiHits = (text.match(nonAsciiRe) || []).length;
    if (nonAsciiHits >= 4 || (text.length > 0 && nonAsciiHits / text.length > 0.15)) {
      nonEn++;
      continue;
    }
    // Fold Latin diacritics (café -> cafe, entrée -> entree) and smart apostrophes
    const folded = text
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[\u2018\u2019]/g, "'");
    const words = (folded.match(wordRe) || []).map((w) => w.toLowerCase());
    if (words.length < 3) continue;
    let enHits = 0;
    let ruHits = 0;
    for (const w of words) {
      if (enWords.has(w)) enHits++;
      if (ruWords.has(w)) ruHits++;
    }
    if ((ruHits >= 2 && ruHits >= enHits) || (words.length >= zeroEnMinWords && enHits === 0)) {
      nonEn++;
    }
  }
  return nonEn / texts.length;
}

/**
 * Exact port of pipeline/validate.py using pinned PapaParse + TextDecoder UTF-8/CP1252 fallback.
 */
function validateCsvBuffer(arrayBuffer, cfg) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length === 0) {
    throw new Error("This file is empty. Please upload a CSV file that contains a column of customer reviews.");
  }

  // Binary file check (null byte in first 4 KB)
  const checkLen = Math.min(bytes.length, 4096);
  for (let i = 0; i < checkLen; i++) {
    if (bytes[i] === 0) {
      throw new Error(
        "This file does not look like a plain CSV text file (binary bytes detected). Please export your spreadsheet as a CSV (.csv) file and try again."
      );
    }
  }

  let encodingUsed = "utf-8";
  let text = "";
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    text = new TextDecoder("windows-1252").decode(bytes);
    encodingUsed = "cp1252";
  }

  if (text.charCodeAt(0) === 0xfeff) {
    text = text.slice(1);
    if (encodingUsed === "utf-8") encodingUsed = "utf-8-sig";
  }

  if (!text.trim()) {
    throw new Error("This file is empty. Please upload a CSV file that contains a column of customer reviews.");
  }

  const parsed = window.Papa.parse(text, {
    header: true,
    skipEmptyLines: true,
  });

  const warnings = [];
  if (encodingUsed !== "utf-8" && encodingUsed !== "utf-8-sig") {
    warnings.push(`File was not UTF-8; automatically decoded using ${encodingUsed.toUpperCase()} encoding.`);
  }

  const fields = parsed.meta?.fields || [];
  if (fields.length === 0) {
    throw new Error("The CSV file has no column headers.");
  }

  const reviewCol = findColumn(fields, cfg.columns.review_aliases);
  if (!reviewCol) {
    const foundCols = fields.slice(0, 10).join(", ");
    throw new Error(
      `Could not find a review text column. Expected a column named one of: ${cfg.columns.review_aliases.slice(0, 5).join(", ")}. Columns found in your file: ${foundCols}.`
    );
  }

  const rawRows = parsed.data || [];
  const originalRowCount = rawRows.length;
  if (originalRowCount === 0) {
    throw new Error("The CSV file has headers but 0 review rows. Please add customer reviews and try again.");
  }

  const dateCol = findColumn(fields, cfg.columns.date_aliases);
  const ratingCol = findColumn(fields, cfg.columns.rating_aliases);
  const branchCol = findColumn(fields, cfg.columns.branch_aliases);

  let validRows = [];
  let blankDropped = 0;
  let validDatesFound = 0;
  let validRatingsFound = 0;

  for (const r of rawRows) {
    const rev = String(r[reviewCol] ?? "").trim();
    if (!rev) {
      blankDropped++;
      continue;
    }
    const item = { review: rev };
    if (dateCol) {
      const iso = parseIsoDate(r[dateCol]);
      item.date = iso || "";
      if (iso) validDatesFound++;
    }
    if (ratingCol) {
      const num = Number(r[ratingCol]);
      if (r[ratingCol] !== "" && r[ratingCol] !== null && r[ratingCol] !== undefined && !Number.isNaN(num)) {
        item.rating = num;
        validRatingsFound++;
      } else {
        item.rating = "";
      }
    }
    if (branchCol) {
      item.branch = String(r[branchCol] ?? "").trim();
    }
    validRows.push(item);
  }

  if (validRows.length === 0) {
    throw new Error(
      `All ${originalRowCount.toLocaleString()} rows in column '${reviewCol}' are blank. Please upload a CSV with non-empty review text.`
    );
  }

  if (blankDropped > 0) {
    warnings.push(`Skipped ${blankDropped.toLocaleString()} blank review row(s).`);
  }

  const hasDate = Boolean(dateCol && validDatesFound > 0);
  if (dateCol && !hasDate) {
    warnings.push(`Found column '${dateCol}', but could not parse valid dates; monthly trend chart will be skipped.`);
  }
  const hasRating = Boolean(ratingCol && validRatingsFound > 0);
  const hasBranch = Boolean(branchCol);

  const totalValidRows = validRows.length;
  const maxRows = cfg.limits.default_max_rows;
  let wasSampled = false;
  if (maxRows && totalValidRows > maxRows) {
    const idxs = sampleIndicesDeterministic(totalValidRows, maxRows, cfg.limits.sample_seed);
    validRows = idxs.map((i) => validRows[i]);
    wasSampled = true;
    warnings.push(
      `Analysed a random sample of ${maxRows.toLocaleString()} of ${totalValidRows.toLocaleString()} reviews (per-run row cap: ${maxRows.toLocaleString()} for fast browser turnaround).`
    );
  }

  const longThresh = cfg.limits.long_word_warning_threshold;
  const longCount = validRows.filter((r) => r.review.split(/\s+/).length > longThresh).length;
  if (longCount > 0) {
    warnings.push(
      `${longCount.toLocaleString()} long review(s) exceed ~${longThresh} words and will be automatically truncated to ${cfg.limits.max_token_length} tokens (keeping start + end).`
    );
  }

  const nonEnRatio = estimateNonEnglishRatio(
    validRows.map((r) => r.review),
    cfg
  );
  if (nonEnRatio >= cfg.language_heuristics.non_english_warning_ratio) {
    warnings.push(
      `Language warning: about ${Math.round(nonEnRatio * 100)}% of reviews in this file appear non-English (e.g., Urdu, Roman Urdu, or another language). Because the models are tuned for English, sentiment and theme accuracy may be noticeably lower.`
    );
  }

  return {
    rows: validRows,
    totalValidRows,
    wasSampled,
    hasDate,
    hasRating,
    hasBranch,
    warnings,
  };
}

/**
 * Exact port of pipeline/summary.py (non-generative Fix-First ranking, severity flags,
 * trigger-sentence quotes, and deterministic plain-English summary).
 */
function buildSummary(rows, cfg) {
  const totalReviews = rows.length;
  let posTotal = 0;
  let neuTotal = 0;
  let negTotal = 0;
  for (const r of rows) {
    if (r.sentiment === "positive") posTotal++;
    else if (r.sentiment === "neutral") neuTotal++;
    else negTotal++;
  }

  const minJudge = cfg.severity.min_mentions_to_judge;
  const seriousPct = cfg.severity.serious_neg_pct_threshold;
  const lowVolCutoff = Math.max(
    cfg.severity.low_volume_min_mentions,
    Math.floor(cfg.severity.low_volume_share * totalReviews)
  );

  const themeRows = cfg.themes.map((t) => {
    const sub = rows.filter((r) => r.themesList.includes(t.key));
    const mentions = sub.length;
    const neg = sub.filter((r) => r.sentiment === "negative").length;
    const neu = sub.filter((r) => r.sentiment === "neutral").length;
    const pos = sub.filter((r) => r.sentiment === "positive").length;
    const negShare = mentions > 0 ? neg / mentions : 0;
    const pctNeg = Number((negShare * 100).toFixed(1));
    const fixScore = negShare * mentions;

    let severity = "";
    if (mentions < minJudge) {
      severity = "Too few to judge";
    } else if (pctNeg > seriousPct) {
      severity = mentions < lowVolCutoff ? "Serious (low volume)" : "Serious";
    }

    // 2-3 most negative trigger sentences (ranked by negScore descending)
    const negSub = sub
      .filter((r) => r.sentiment === "negative")
      .sort((a, b) => b.negScore - a.negScore);

    const quotes = [];
    const seenQuotes = new Set();
    for (const item of negSub) {
      const trig = item.triggerSentences[t.key] || item.review;
      const q = truncateQuote(trig, 220);
      if (!seenQuotes.has(q)) {
        seenQuotes.add(q);
        quotes.push(q);
      }
      if (quotes.length >= 3) break;
    }

    return {
      key: t.key,
      display: t.display,
      mentions,
      pctNeg,
      neg,
      neu,
      pos,
      severity,
      fixScore,
      quotes,
      topQuote: quotes[0] || "No negative mentions",
    };
  });

  themeRows.sort((a, b) => {
    if (b.fixScore !== a.fixScore) return b.fixScore - a.fixScore;
    if (b.pctNeg !== a.pctNeg) return b.pctNeg - a.pctNeg;
    return b.mentions - a.mentions;
  });
  themeRows.forEach((row, idx) => {
    row.priority = idx + 1;
  });

  // Deterministic plain-English paragraph (HTML-formatted with bold highlights)
  const parts = [];
  if (totalReviews > 0) {
    parts.push(
      `Analyzed <strong>${totalReviews.toLocaleString()} reviews</strong>: ` +
        `<strong>${((posTotal / totalReviews) * 100).toFixed(1)}% positive</strong> (${posTotal.toLocaleString()}), ` +
        `<strong>${((neuTotal / totalReviews) * 100).toFixed(1)}% neutral</strong> (${neuTotal.toLocaleString()}), and ` +
        `<strong>${((negTotal / totalReviews) * 100).toFixed(1)}% negative</strong> (${negTotal.toLocaleString()}).`
    );
  }

  const activeNeg = themeRows.filter((r) => r.neg > 0);
  if (activeNeg.length === 0) {
    parts.push("No negative theme clusters were detected in this dataset.");
  } else {
    const top = activeNeg[0];
    parts.push(
      `<strong>${escapeHtml(top.display)}</strong> is the biggest problem to fix first: ` +
        `<strong>${top.neg.toLocaleString()} of ${top.mentions.toLocaleString()} mentions (${top.pctNeg.toFixed(1)}%)</strong> are negative.`
    );
    if (activeNeg.length >= 2) {
      const second = activeNeg[1];
      parts.push(
        `Next priority is <strong>${escapeHtml(second.display)}</strong> ` +
          `(${second.neg.toLocaleString()} of ${second.mentions.toLocaleString()} mentions negative, ${second.pctNeg.toFixed(1)}%).`
      );
    }
    if (activeNeg.length >= 3) {
      const third = activeNeg[2];
      parts.push(
        `<strong>${escapeHtml(third.display)}</strong> ranks third ` +
          `(${third.neg.toLocaleString()} of ${third.mentions.toLocaleString()} mentions negative, ${third.pctNeg.toFixed(1)}%).`
      );
    }
  }

  const mentioned = themeRows.filter((r) => r.mentions > 0);
  if (mentioned.length > 0) {
    const minVolForBest = Math.min(5, Math.max(1, Math.floor(totalReviews / 20)));
    const pool = mentioned.filter((r) => r.mentions >= minVolForBest);
    const candidates = (pool.length > 0 ? pool : mentioned).slice().sort((a, b) => {
      const aPct = a.pos / a.mentions;
      const bPct = b.pos / b.mentions;
      if (bPct !== aPct) return bPct - aPct;
      return b.pos - a.pos;
    });
    const best = candidates[0];
    if (best.pos > 0) {
      parts.push(
        `Customers are happiest with <strong>${escapeHtml(best.display)}</strong>: ` +
          `<strong>${best.pos.toLocaleString()} of ${best.mentions.toLocaleString()} mentions (${((best.pos / best.mentions) * 100).toFixed(1)}%)</strong> are positive.`
      );
    }
  }

  const zeroThemes = themeRows.filter((r) => r.mentions === 0).map((r) => r.display);
  if (zeroThemes.length > 0) {
    parts.push(`No reviews matched: ${escapeHtml(zeroThemes.join(", "))}.`);
  }

  return {
    themeRows,
    summaryHtml: parts.join(" "),
  };
}

function buildExportCsv(rows, hasDate, hasBranch, hasRating) {
  const cols = ["review", "sentiment", "sentiment_confidence", "themes"];
  if (hasDate) cols.push("date");
  if (hasBranch) cols.push("branch");
  if (hasRating) cols.push("rating");

  const data = rows.map((r) => {
    const obj = {
      review: r.review,
      sentiment: r.sentiment,
      sentiment_confidence: r.confidence,
      themes: r.themesList.length > 0 ? r.themesList.join(", ") : "other / general",
    };
    if (hasDate) obj.date = r.date || "";
    if (hasBranch) obj.branch = r.branch || "";
    if (hasRating) obj.rating = r.rating ?? "";
    return obj;
  });

  return window.Papa.unparse({ fields: cols, data });
}

function setBusy(isBusy) {
  analyzeBtn.disabled = isBusy;
  sampleBtn.disabled = isBusy;
  csvInput.disabled = isBusy;
}

function showProgress(percent, title, sub = "") {
  progressPanel.classList.remove("hidden");
  const clamped = Math.max(0, Math.min(100, percent));
  progressTitle.textContent = title;
  progressPct.textContent = `${Math.round(clamped)}%`;
  progressBar.style.width = `${clamped.toFixed(1)}%`;
  progressSub.textContent = sub;
}

function hideProgress() {
  progressPanel.classList.add("hidden");
}

function showError(message) {
  // Always clear old results when a new error occurs
  resultsSection.classList.add("hidden");
  hideProgress();
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.classList.add("hidden");
  errorBanner.textContent = "";
}

function renderSeverityBadge(severity) {
  if (!severity) return "";
  if (severity === "Serious") return `<span class="badge badge-serious">Serious</span>`;
  if (severity === "Serious (low volume)") return `<span class="badge badge-lowvol">Serious (low volume)</span>`;
  return `<span class="badge badge-too-few">${escapeHtml(severity)}</span>`;
}

function renderCharts(themeRows, rows, hasDate, isSample) {
  const themeCanvas = document.getElementById("theme-chart");
  if (themeChartInstance) themeChartInstance.destroy();

  themeChartInstance = new window.Chart(themeCanvas, {
    type: "bar",
    data: {
      labels: themeRows.map((r) => r.display),
      datasets: [
        { label: "Negative", data: themeRows.map((r) => r.neg), backgroundColor: "#dc2626" },
        { label: "Neutral", data: themeRows.map((r) => r.neu), backgroundColor: "#f59e0b" },
        { label: "Positive", data: themeRows.map((r) => r.pos), backgroundColor: "#16a34a" },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { stacked: true, beginAtZero: true, title: { display: true, text: "Review Mentions" } },
        y: { stacked: true },
      },
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });

  if (trendChartInstance) {
    trendChartInstance.destroy();
    trendChartInstance = null;
  }

  if (!hasDate) {
    trendCard.classList.add("hidden");
    noDateNote.classList.remove("hidden");
    return;
  }

  // Group by YYYY-MM
  const byMonth = new Map();
  for (const r of rows) {
    if (!r.date || r.date.length < 7) continue;
    const month = r.date.slice(0, 7);
    if (!byMonth.has(month)) byMonth.set(month, { neg: 0, neu: 0, pos: 0 });
    const bucket = byMonth.get(month);
    if (r.sentiment === "negative") bucket.neg++;
    else if (r.sentiment === "positive") bucket.pos++;
    else bucket.neu++;
  }

  const months = Array.from(byMonth.keys()).sort();
  if (months.length === 0) {
    trendCard.classList.add("hidden");
    noDateNote.classList.remove("hidden");
    return;
  }

  trendCard.classList.remove("hidden");
  noDateNote.classList.add("hidden");
  trendTitle.textContent = isSample ? "Monthly Sentiment Trend (SIMULATED Demo Dates)" : "Monthly Sentiment Trend";

  const negPctSeries = months.map((m) => {
    const b = byMonth.get(m);
    const tot = b.neg + b.neu + b.pos;
    return tot > 0 ? Number(((b.neg / tot) * 100).toFixed(1)) : 0;
  });
  const posPctSeries = months.map((m) => {
    const b = byMonth.get(m);
    const tot = b.neg + b.neu + b.pos;
    return tot > 0 ? Number(((b.pos / tot) * 100).toFixed(1)) : 0;
  });

  const trendCanvas = document.getElementById("trend-chart");
  trendChartInstance = new window.Chart(trendCanvas, {
    type: "line",
    data: {
      labels: months,
      datasets: [
        {
          label: "% Negative",
          data: negPctSeries,
          borderColor: "#dc2626",
          backgroundColor: "rgba(220,38,38,0.12)",
          tension: 0.25,
          borderWidth: 2.5,
        },
        {
          label: "% Positive",
          data: posPctSeries,
          borderColor: "#16a34a",
          backgroundColor: "rgba(22,163,74,0.12)",
          tension: 0.25,
          borderWidth: 2.5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 100, title: { display: true, text: "Share of Reviews (%)" } },
        x: { title: { display: true, text: "Month" } },
      },
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

function renderResults(ctx, workerMsg) {
  const { validation, isSample, runStartMs } = ctx;
  const rows = validation.rows.map((r, i) => ({
    ...r,
    sentiment: workerMsg.sentiments[i],
    confidence: workerMsg.confidences[i],
    negScore: workerMsg.negScores[i],
    posScore: workerMsg.posScores[i],
    themesList: workerMsg.assignedThemes[i],
    triggerSentences: workerMsg.triggerSentences[i],
  }));

  const summary = buildSummary(rows, sharedConfig);
  lastExportCsv = buildExportCsv(rows, validation.hasDate, validation.hasBranch, validation.hasRating);

  // Notices
  const noticeItems = [];
  if (isSample) {
    noticeItems.push(
      `<strong>Demo Sample Notice:</strong> <code>demo_150.csv</code> contains 150 restaurant reviews whose <code>date</code> and <code>branch</code> columns are <strong>SIMULATED</strong> for demonstration. Review texts come from Yelp's public dataset (non-commercial, educational use).`
    );
  }
  for (const w of validation.warnings) {
    noticeItems.push(escapeHtml(w));
  }
  if (noticeItems.length > 0) {
    runNotices.innerHTML = `<ul>${noticeItems.map((n) => `<li>${n}</li>`).join("")}</ul>`;
    runNotices.classList.remove("hidden");
  } else {
    runNotices.classList.add("hidden");
    runNotices.innerHTML = "";
  }

  // Runtime line (analysis time excluding one-time download)
  const sentSec = workerMsg.timings.sentimentMs / 1000;
  const themeSec = workerMsg.timings.themesMs / 1000;
  const inferSec = sentSec + themeSec;
  const secPer100 = (inferSec / Math.max(1, rows.length)) * 100;
  const loadNote = workerMsg.loadInfo?.alreadyLoaded
    ? "models reused from cache"
    : `first-time model load: ${(workerMsg.loadInfo.firstLoadMs / 1000).toFixed(1)}s`;

  runtimeBar.innerHTML =
    `<strong>Browser runtime:</strong> Processed <strong>${rows.length.toLocaleString()} reviews</strong> in ` +
    `<strong>${inferSec.toFixed(2)}s</strong> (<strong>${secPer100.toFixed(2)}s per 100 reviews</strong> — ` +
    `sentiment: ${sentSec.toFixed(2)}s, themes: ${themeSec.toFixed(2)}s; ${loadNote}).`;

  summaryParagraph.innerHTML = summary.summaryHtml;

  // Fix-First table
  fixTableBody.innerHTML = summary.themeRows
    .map(
      (r) => `
      <tr>
        <td class="num">${r.priority}</td>
        <td class="theme-col">${escapeHtml(r.display)}</td>
        <td class="num">${r.mentions.toLocaleString()}</td>
        <td class="num">${r.pctNeg.toFixed(1)}%</td>
        <td class="num">${r.neg.toLocaleString()}</td>
        <td class="num">${r.neu.toLocaleString()}</td>
        <td class="num">${r.pos.toLocaleString()}</td>
        <td>${renderSeverityBadge(r.severity)}</td>
        <td class="quote-col">${escapeHtml(r.topQuote)}</td>
      </tr>`
    )
    .join("");

  // Trigger-sentence quotes
  const quoteGroups = summary.themeRows
    .filter((r) => r.quotes.length > 0)
    .map(
      (r) => `
      <div class="quote-group">
        <div class="quote-group-head">${r.priority}. ${escapeHtml(r.display)} — ${r.neg.toLocaleString()} negative of ${r.mentions.toLocaleString()} mentions (${r.pctNeg.toFixed(1)}%)</div>
        <ul>${r.quotes.map((q) => `<li>"${escapeHtml(q)}"</li>`).join("")}</ul>
      </div>`
    );

  quotesList.innerHTML =
    quoteGroups.length > 0 ? quoteGroups.join("") : "<p class='table-help'>No negative customer quotes found for any theme.</p>";

  // Reveal results before rendering Chart.js canvases so responsive sizing measures correctly
  resultsSection.classList.remove("hidden");
  renderCharts(summary.themeRows, rows, validation.hasDate, isSample);
  hideProgress();
  setBusy(false);

  // Expose metrics & per-review rows cleanly for automated verification / console inspection
  window.__FEEDBACK_RADAR_LAST_RUN__ = {
    rows: rows.length,
    inferSec,
    secPer100,
    sentimentSec: sentSec,
    themesSec: themeSec,
    loadInfo: workerMsg.loadInfo,
    totalWallSec: (performance.now() - runStartMs) / 1000,
  };
  window.__FEEDBACK_RADAR_LAST_ROWS__ = rows;
}

function initWorker() {
  if (worker) return worker;
  worker = new Worker("./worker.js", { type: "module" });
  worker.addEventListener("message", (event) => {
    const msg = event.data;
    if (msg.type === "download_progress") {
      const mbLoaded = (msg.loadedBytes / (1024 * 1024)).toFixed(1);
      const mbTotal = (msg.totalBytes / (1024 * 1024)).toFixed(1);
      const sub =
        msg.totalBytes > 0
          ? `One-time download (${mbLoaded} / ${mbTotal} MB) — cached by your browser for future visits. ${msg.file ? `File: ${msg.file}` : ""}`
          : "One-time model download — cached by your browser for future visits.";
      showProgress(msg.percent, `Downloading AI models: ${msg.stage}…`, sub);
    } else if (msg.type === "models_ready") {
      showProgress(5, "Models ready! Starting review analysis…", "Cached locally in your browser.");
    } else if (msg.type === "analysis_progress") {
      showProgress(msg.percent, msg.title, "Running privately in your browser (Web Worker).");
    } else if (msg.type === "analysis_complete") {
      if (activeRunContext && msg.runId === currentRunId) {
        renderResults(activeRunContext, msg);
      }
    } else if (msg.type === "error") {
      setBusy(false);
      showError(`Analysis failed: ${msg.message}`);
    }
  });
  worker.addEventListener("error", (err) => {
    setBusy(false);
    showError(`Browser worker error: ${err.message || "Could not start model worker."}`);
  });
  return worker;
}

async function startAnalysisFromBuffer(arrayBuffer, isSample) {
  clearError();
  setBusy(true);
  const runStartMs = performance.now();

  try {
    if (!sharedConfig) {
      const resp = await fetch(CONFIG_URL);
      if (!resp.ok) throw new Error(`Could not load ${CONFIG_URL} (HTTP ${resp.status}).`);
      sharedConfig = await resp.json();
    }

    showProgress(2, "Checking CSV file…", "Validating columns, encoding, and row limits.");
    const validation = validateCsvBuffer(arrayBuffer, sharedConfig);

    currentRunId++;
    activeRunContext = { validation, isSample, runStartMs };

    const w = initWorker();
    w.postMessage({
      type: "analyze",
      runId: currentRunId,
      config: sharedConfig,
      texts: validation.rows.map((r) => r.review),
    });
  } catch (err) {
    setBusy(false);
    showError(err instanceof Error ? err.message : String(err));
  }
}

// File picker & drag-and-drop
function handleFileSelection(file) {
  selectedFile = file;
  if (file) {
    dropzoneTitle.textContent = `Selected: ${file.name}`;
    dropzoneSub.textContent = `${(file.size / 1024).toFixed(1)} KB — click "Analyze uploaded CSV" to run.`;
    clearError();
  }
}

csvInput.addEventListener("change", () => {
  if (csvInput.files && csvInput.files[0]) {
    handleFileSelection(csvInput.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.[0]) {
    handleFileSelection(e.dataTransfer.files[0]);
  }
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) {
    showError("Please upload a CSV file first, or click 'Try the sample file'.");
    return;
  }
  const buf = await selectedFile.arrayBuffer();
  await startAnalysisFromBuffer(buf, false);
});

sampleBtn.addEventListener("click", async () => {
  clearError();
  setBusy(true);
  try {
    showProgress(1, "Loading demo sample file…", "Fetching demo_150.csv (150 restaurant reviews).");
    const resp = await fetch(DEMO_CSV_URL);
    if (!resp.ok) throw new Error(`Could not load sample file (${DEMO_CSV_URL}, HTTP ${resp.status}).`);
    const buf = await resp.arrayBuffer();
    await startAnalysisFromBuffer(buf, true);
  } catch (err) {
    setBusy(false);
    showError(err instanceof Error ? err.message : String(err));
  }
});

downloadBtn.addEventListener("click", () => {
  if (!lastExportCsv) return;
  const blob = new Blob([lastExportCsv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "feedback_radar_results.csv";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
});

// Preload shared themes.json on page load (fast, tiny JSON)
fetch(CONFIG_URL)
  .then((r) => r.json())
  .then((cfg) => {
    sharedConfig = cfg;
    dropzoneSub.textContent = `Files over ${cfg.limits.default_max_rows.toLocaleString()} reviews automatically analyse a random sample of ${cfg.limits.default_max_rows.toLocaleString()} for fast browser turnaround.`;
  })
  .catch(() => {
    // Will retry and surface error on run if missing
  });
