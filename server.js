// QVAC Playground (folder still test/25-llm-lab, port 3045). The UI of the QVAC SDK: chat with local
// LLMs (live tok/s + TTFT), benchmark them into shareable cards, browse+download models from the
// registry with real progress, check what fits your machine, and manage the SDK itself - all
// 100% on-device. Node http + ws, zero frontend deps, no bundler.
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";
import * as SDK from "@qvac/sdk";
import { detectHardware } from "./lib/hardware.js";
import { fitVerdict } from "./lib/fit.js";
import {
  getFolders, addFolder, removeFolder, scanModels, modelByKey,
  searchRegistry, getRegistry, startDownload, cancelDownload, DEFAULT_MODELS_DIR,
} from "./lib/models.js";
import * as SdkMgr from "./lib/sdk.js";

const { loadModel, unloadModel, completion, embed, textToSpeech, transcribe, translate, diffusion, upscale, classify, ragIngest, ragSearch, ragCloseWorkspace, MODEL_TYPES } = SDK;
const MAX_B64 = 54 * 2 ** 20; // ~40 MB decoded cap for uploaded images/audio (base64 length)
let ragSeq = 0; // process-unique RAG workspace counter (never resets, unlike per-connection reqId)
const AUDIO_EXTS = SDK.SUPPORTED_AUDIO_FORMATS || [".mp3", ".m4a", ".ogg", ".wav", ".flac", ".aac", ".raw"];
const PORT = process.env.PORT || 3045;
const DIR = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC = path.join(DIR, "public");

// modelType for chat: the non-deprecated engine string ("llamacpp-completion"), never the "llm" alias.
const LLM_TYPE = MODEL_TYPES?.llamacppCompletion || "llamacpp-completion";

// ---- feature-detect the installed SDK at boot ----
// Every capability tab is gated on the functions its handler needs actually existing in this SDK
// build, so the UI stays honest across versions. This is the boot-time detect P0 requires.
const has = (...names) => names.every((n) => typeof SDK[n] === "function");
const CAPABILITIES = [
  { id: "chat", group: "Text", label: "Chat", fns: ["completion"], modality: "llm", implemented: true },
  { id: "embed", group: "Text", label: "Embeddings", fns: ["embed"], modality: "embeddings", implemented: false },
  { id: "rag", group: "Text", label: "RAG", fns: ["ragIngest", "ragSearch"], modality: "embeddings", implemented: false },
  { id: "transcribe", group: "Audio", label: "Transcribe", fns: ["transcribe"], modality: "whisper", implemented: false },
  { id: "tts", group: "Audio", label: "Speak", fns: ["textToSpeech"], modality: "tts", implemented: false },
  { id: "translate", group: "Audio", label: "Translate", fns: ["translate"], modality: "nmt", implemented: false },
  { id: "diffusion", group: "Image", label: "Generate", fns: ["diffusion"], modality: "diffusion", implemented: false },
  { id: "upscale", group: "Image", label: "Upscale", fns: ["upscale"], modality: "diffusion", implemented: false },
  { id: "classify", group: "Image", label: "Classify", fns: ["classify"], modality: "classification", implemented: false },
  { id: "ocr", group: "Image", label: "OCR", fns: ["completion"], modality: "ocr", implemented: false },
  { id: "see", group: "Image", label: "See (VLM)", fns: ["completion"], modality: "vision", implemented: false },
  { id: "finetune", group: "Advanced", label: "Fine-tune", fns: ["finetune"], modality: "llm", implemented: false },
].map((c) => ({ ...c, available: has(...c.fns) }));

// Curated, guaranteed-loadable model picks per capability. SDK model constants resolve every
// component (a diffusion/TTS model is often a multi-file set), which loading a bare local .gguf by
// path does not - so capabilities load by constant. Only picks whose constant exists are offered.
function pick(constName, label, extra) {
  const c = SDK[constName];
  return c && c.src ? { name: label, src: c.src, engine: c.engine, modelId: c.modelId, ...(extra || {}) } : null;
}
// a Bergamot direction pick (carries from/to for the load config)
function berg(from, to, label) {
  const c = SDK[`BERGAMOT_${from.toUpperCase()}_${to.toUpperCase()}`];
  return c && c.src ? { name: label, src: c.src, from, to } : null;
}
// a VLM pick (main model + its projection/mmproj companion)
function vlm(mainConst, mmprojConst, label) {
  const c = SDK[mainConst], p = SDK[mmprojConst];
  return c && c.src && p && p.src ? { name: label, src: c.src, mmproj: p.src, modelId: c.modelId } : null;
}
// a split-layout diffusion pick (FLUX = base + LLM text-encoder + VAE). Only offered if ALL parts
// resolve on this SDK build, so we never advertise a model that would fail at load for missing companions.
function splitDiffusion(mainConst, label, llmConst, vaeConst) {
  const c = SDK[mainConst], llm = SDK[llmConst], vae = SDK[vaeConst];
  if (!(c && c.src && llm && llm.src && vae && vae.src)) return null;
  return { name: label, src: c.src, engine: c.engine, modelId: c.modelId, cfg: { llmModelSrc: llm.src, vaeModelSrc: vae.src } };
}
const MODEL_PICKS = {
  embed: [pick("EMBEDDINGGEMMA_300M_Q4_0", "EmbeddingGemma 300M · Q4"), pick("EMBEDDINGGEMMA_300M_Q8_0", "EmbeddingGemma 300M · Q8")].filter(Boolean),
  tts: [pick("TTS_EN_SUPERTONIC_Q8_0", "Supertonic · Q8"), pick("TTS_EN_SUPERTONIC_Q4_0", "Supertonic · Q4")].filter(Boolean),
  transcribe: [pick("PARAKEET_TDT_0_6B_V3_Q8_0", "Parakeet 0.6B · multilingual · Q8"), pick("PARAKEET_TDT_0_6B_V3_Q4_0", "Parakeet 0.6B · multilingual · Q4")].filter(Boolean),
  translate: [berg("en", "fr", "English → French"), berg("fr", "en", "French → English"), berg("en", "es", "English → Spanish"), berg("es", "en", "Spanish → English"), berg("en", "de", "English → German"), berg("de", "en", "German → English"), berg("en", "it", "English → Italian"), berg("en", "zh", "English → Chinese"), berg("en", "ru", "English → Russian"), berg("en", "ja", "English → Japanese")].filter(Boolean),
  // SD 2.1 + SDXL load standalone. FLUX.2 Klein is a split-layout model: it needs an LLM text-encoder
  // (llmModelSrc) + its VAE (vaeModelSrc) passed at load (per the SDK's diffusion-flux2-klein example).
  diffusion: [
    pick("SD_V2_1_1B_Q4_0", "Stable Diffusion 2.1 · Q4"),
    pick("SD_V2_1_1B_Q8_0", "Stable Diffusion 2.1 · Q8"),
    pick("SDXL_BASE_1_0_3B_Q4_0", "SDXL Base 1.0 · Q4"),
    splitDiffusion("FLUX_2_KLEIN_4B_Q4_0", "FLUX.2 Klein 4B · Q4", "QWEN3_4B_Q4_K_M", "FLUX_2_KLEIN_4B_VAE"),
  ].filter(Boolean),
  upscale: [pick("REALESRGAN_X4PLUS", "RealESRGAN x4plus"), pick("REALESRGAN_X4PLUS_ANIME_6B", "RealESRGAN x4plus anime")].filter(Boolean),
  see: [vlm("QWEN3VL_2B_MULTIMODAL_Q4_K", "MMPROJ_QWEN3VL_2B_MULTIMODAL_Q4_K", "Qwen3-VL 2B"), vlm("SMOLVLM2_500M_MULTIMODAL_Q8_0", "MMPROJ_SMOLVLM2_500M_MULTIMODAL_Q8_0", "SmolVLM2 500M")].filter(Boolean),
  ocr: [vlm("OCR_0_6B_MULTIMODAL_Q4_K_M", "MMPROJ_OCR_0_6B_MULTIMODAL_F16", "QVAC OCR 0.6B · multimodal")].filter(Boolean),
  rag: [pick("EMBEDDINGGEMMA_300M_Q4_0", "EmbeddingGemma 300M · Q4")].filter(Boolean),
  finetune: [pick("QWEN3_600M_INST_Q4", "Qwen3 0.6B (LoRA base)")].filter(Boolean),
  classify: [], // this registry build ships no image-classification models
};
// Some diffusion models need extra load-time companions (FLUX = LLM text-encoder + VAE). Map src -> config.
const DIFFUSION_LOAD_CFG = {};
for (const p of MODEL_PICKS.diffusion) if (p.cfg) DIFFUSION_LOAD_CFG[p.src] = p.cfg;
// audio duration (seconds) from a WAV header, for the RTF metric; null for other formats.
function wavSeconds(buf) {
  try {
    if (buf.length < 44 || buf.toString("ascii", 0, 4) !== "RIFF") return null;
    const byteRate = buf.readUInt32LE(28);
    // find the "data" chunk size (not always at 40 if extra chunks precede it)
    let off = 12;
    while (off + 8 <= buf.length) {
      const id = buf.toString("ascii", off, off + 4), size = buf.readUInt32LE(off + 4);
      if (id === "data") return byteRate > 0 ? +(size / byteRate).toFixed(2) : null;
      off += 8 + size + (size & 1);
    }
  } catch {}
  return null;
}
// Supertonic's spoken-language set on this SDK version (validated at load; wrong lang throws). This
// list is version-gated - it came from the SDK's own load-time validation on 0.15.0.
const TTS_LANGS = ["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"];

// Bergamot translation: which languages have an EN pair (so any from<->to works, pivoting via EN).
const bergConst = (from, to) => SDK[`BERGAMOT_${from.toUpperCase()}_${to.toUpperCase()}`];
const LANG_NAMES = { en: "English", fr: "French", es: "Spanish", de: "German", it: "Italian", pt: "Portuguese", nl: "Dutch", pl: "Polish", ru: "Russian", uk: "Ukrainian", cs: "Czech", zh: "Chinese", ja: "Japanese", ko: "Korean", ar: "Arabic", hi: "Hindi", tr: "Turkish", vi: "Vietnamese", id: "Indonesian", fa: "Persian", he: "Hebrew", el: "Greek", bg: "Bulgarian", ro: "Romanian", sv: "Swedish", da: "Danish", fi: "Finnish", nb: "Norwegian", et: "Estonian", is: "Icelandic", ca: "Catalan", sl: "Slovenian", sk: "Slovak", lt: "Lithuanian", lv: "Latvian", hr: "Croatian", hu: "Hungarian", ms: "Malay", bn: "Bengali", ta: "Tamil", te: "Telugu", ml: "Malayalam", kn: "Kannada", gu: "Gujarati", th: "Thai", sq: "Albanian", sr: "Serbian", bs: "Bosnian", az: "Azerbaijani", mt: "Maltese", nn: "Norwegian (Nynorsk)" };
const BERG_LANGS = (() => {
  // Keep only languages with BOTH en->X and X->en pairs, plus en. That guarantees every from/to
  // combination among the list resolves (direct when English is involved, else via the en pivot),
  // dropping source-only tongues (be/mt/nn) that would be dead-ends as a target.
  const both = new Set(["en"]);
  for (const k of Object.keys(SDK)) {
    const m = k.match(/^BERGAMOT_EN_([A-Z]{2})$/);
    if (m && SDK[`BERGAMOT_${m[1]}_EN`]) both.add(m[1].toLowerCase());
  }
  return [...both].sort().map((code) => ({ code, name: LANG_NAMES[code] || code.toUpperCase() }));
})();
const TTS_SR = { supertonic: 44100, chatterbox: 24000 }; // native output rate per engine

// Build a 16-bit PCM mono WAV from int16 samples (returned base64 for the browser to play/download).
function wavFromPcm16(samples, sampleRate) {
  const n = samples.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write("WAVE", 8);
  buf.write("fmt ", 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24); buf.writeUInt32LE(sampleRate * 2, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write("data", 36); buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) { let v = Math.max(-32768, Math.min(32767, Math.round(samples[i]))); buf.writeInt16LE(v, 44 + i * 2); }
  return buf.toString("base64");
}

// Write an uploaded image to a temp file (for VLM/OCR attachments, which take a file path).
function writeTempImage(b64, filename) {
  let ext = path.extname(String(filename || "")).toLowerCase();
  if (!/\.(png|jpe?g|webp|bmp|gif)$/.test(ext)) ext = ".png";
  // random suffix + exclusive create (wx) so concurrent requests can't collide or follow a planted symlink
  const tmp = path.join(os.tmpdir(), `qvac-img-${process.pid}-${crypto.randomBytes(6).toString("hex")}${ext}`);
  fs.writeFileSync(tmp, Buffer.from(b64, "base64"), { flag: "wx" });
  return tmp;
}
// Run a vision-language model (See / OCR): main model + its mmproj projection + an image attachment.
async function runVlm(mainSrc, mmprojSrc, imagePath, prompt, onToken) {
  const modelId = await ensureLoaded(mainSrc, LLM_TYPE, { ctx_size: 4096, projectionModelSrc: mmprojSrc });
  const t0 = Date.now();
  let ttft = null, text = "";
  const run = completion({ modelId, history: [{ role: "user", content: prompt, attachments: [{ path: imagePath }] }], stream: true });
  for await (const ev of run.events) { if (ev.type === "contentDelta") { if (ttft === null) ttft = Date.now() - t0; text += ev.text; onToken?.(ev.text); } }
  let final = {}; try { final = await run.final; } catch {}
  const stats = (final && final.stats) || {};
  return {
    text: (final.contentText || text), ms: Date.now() - t0,
    ttft: stats.timeToFirstToken != null ? +stats.timeToFirstToken.toFixed(1) : (ttft ?? 0),
    tokPerSec: stats.tokensPerSecond != null ? +stats.tokensPerSecond.toFixed(1) : 0,
    device: stats.backendDevice || "?",
  };
}

// ---- "Show the code": server-owned snippet generation (single source of truth = the real args) ----
// Reverse-map a model .src back to its exported SDK constant NAME so snippets read idiomatically
// (e.g. QWEN3_4B_INST_Q4_K_M) instead of a raw registry:// URL.
const SRC_TO_CONST = {};
for (const [k, v] of Object.entries(SDK)) { if (v && typeof v === "object" && typeof v.src === "string") SRC_TO_CONST[v.src] = k; }
// Returns { ref, imp } — `ref` is what to write in code, `imp` is a constant to add to the import (or null).
function constRef(src) {
  if (!src) return { ref: '"/path/to/model.gguf"', imp: null };
  const name = SRC_TO_CONST[src];
  if (name) return { ref: name, imp: name };
  if (/^(registry|https?|hyper|pear):/i.test(src)) return { ref: JSON.stringify(src), imp: null };
  return { ref: '"/path/to/model.gguf"', imp: null }; // local file path -> generic placeholder
}
const imp = (fns, consts) => `import { ${[...fns, ...consts.filter(Boolean)].join(", ")} } from "@qvac/sdk";`;
// Build the exact snippet for an op given the request message.
function codeFor(m) {
  const op = m.op;
  const chatSrc = () => constRef(m.localPath || modelByKey(m.key, HW)?.path);
  if (op === "chat") {
    const s = chatSrc();
    return `${imp(["loadModel", "completion"], [s.imp])}

const modelId = await loadModel({
  modelSrc: ${s.ref},
  modelType: "llamacpp-completion",
  modelConfig: { device: "gpu", ctx_size: 4096, reasoning_budget: 0 },
});

const history = [{ role: "user", content: "Hello, who are you?" }];
const run = completion({ modelId, history, stream: true });
for await (const ev of run.events)
  if (ev.type === "contentDelta") process.stdout.write(ev.text);`;
  }
  const s = constRef(m.src);
  if (op === "embed") return `${imp(["loadModel", "embed"], [s.imp])}

const modelId = await loadModel({ modelSrc: ${s.ref}, modelType: "llamacpp-embedding" });
const { embedding } = await embed({ modelId, text: ["first text", "second text"] }); // number[][]`;
  if (op === "tts") return `${imp(["loadModel", "textToSpeech"], [s.imp])}

const modelId = await loadModel({
  modelSrc: ${s.ref},
  modelType: "tts-ggml",
  modelConfig: { ttsEngine: "supertonic", language: ${JSON.stringify(m.language || "en")} },
});
const res = textToSpeech({ modelId, text: "Hello from QVAC." });
const pcm = []; for await (const s of res.bufferStream) pcm.push(s); // int16 samples @ 44100 Hz`;
  if (op === "transcribe") return `${imp(["loadModel", "transcribe"], [s.imp])}

const modelId = await loadModel({ modelSrc: ${s.ref}, modelType: "parakeet-transcription" });
const text = await transcribe({ modelId, audioChunk: "/path/to/audio.wav" });`;
  if (op === "translate") {
    const pv = m._pivotSrc ? constRef(m._pivotSrc) : null; // non-EN<->non-EN pivots through English
    const cfgLine = pv
      ? `modelConfig: { engine: "Bergamot", from: ${JSON.stringify(m.from || "en")}, to: ${JSON.stringify(m.to || "fr")}, pivotModel: { modelSrc: ${pv.ref} } }`
      : `modelConfig: { engine: "Bergamot", from: ${JSON.stringify(m.from || "en")}, to: ${JSON.stringify(m.to || "fr")} }`;
    return `${imp(["loadModel", "translate"], [s.imp, pv?.imp])}

const modelId = await loadModel({
  modelSrc: ${s.ref},
  modelType: "nmtcpp-translation",
  ${cfgLine},
});
const { text } = translate({ modelId, text: "Good morning.", modelType: "nmt", stream: false });
console.log(await text);`;
  }
  if (op === "diffusion") {
    const cfg = DIFFUSION_LOAD_CFG[m.src]; // FLUX-style split-layout models carry companion srcs
    const llm = cfg?.llmModelSrc ? constRef(cfg.llmModelSrc) : null;
    const vae = cfg?.vaeModelSrc ? constRef(cfg.vaeModelSrc) : null;
    const cfgLine = cfg
      ? `\n  modelConfig: { llmModelSrc: ${llm.ref}, vaeModelSrc: ${vae.ref} }, // FLUX.2 needs an LLM text-encoder + VAE`
      : "";
    return `${imp(["loadModel", "diffusion"], [s.imp, llm?.imp, vae?.imp])}

const modelId = await loadModel({
  modelSrc: ${s.ref},
  modelType: "sdcpp-generation",${cfgLine}
});
const res = diffusion({ modelId, prompt: ${JSON.stringify(m.prompt || "a red apple")}, width: ${m.size || 512}, height: ${m.size || 512}, steps: ${m.steps || 20} });
for await (const tick of res.progressStream) { /* {step,totalSteps} */ }
const [png] = await res.outputs; // Uint8Array (PNG)`;
  }
  if (op === "upscale") return `${imp(["loadModel", "upscale"], [s.imp])}
import fs from "node:fs";

const modelId = await loadModel({ modelSrc: ${s.ref}, modelType: "sdcpp-generation", modelConfig: { mode: "upscale" } });
const res = upscale({ modelId, image: fs.readFileSync("input.png") });
const [png] = await res.outputs; // 4x upscaled PNG`;
  if (op === "see" || op === "ocr") {
    const mm = constRef(m.mmproj);
    const prompt = op === "ocr" ? "Transcribe all text in this image." : (m.question || "What is in this image?");
    return `${imp(["loadModel", "completion"], [s.imp, mm.imp])}

const modelId = await loadModel({
  modelSrc: ${s.ref},
  modelType: "llamacpp-completion",
  modelConfig: { ctx_size: 4096, projectionModelSrc: ${mm.ref} }, // mmproj = vision projection
});
const run = completion({
  modelId,
  history: [{ role: "user", content: ${JSON.stringify(prompt)}, attachments: [{ path: "image.png" }] }],
  stream: true,
});
for await (const ev of run.events)
  if (ev.type === "contentDelta") process.stdout.write(ev.text);`;
  }
  if (op === "rag") return `${imp(["loadModel", "ragIngest", "ragSearch"], [s.imp])}

const modelId = await loadModel({ modelSrc: ${s.ref}, modelType: "llamacpp-embedding" });
await ragIngest({ modelId, documents: ["document one", "document two"], workspace: "my-docs" });
const hits = await ragSearch({ modelId, query: ${JSON.stringify(m.query || "your question")}, topK: 5, workspace: "my-docs" });`;
  return null;
}

// cosine similarity matrix for a set of vectors (so the UI can show "these two are 0.87 similar").
function cosineMatrix(vecs) {
  const norm = vecs.map((v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  return vecs.map((a, i) => vecs.map((b, j) => +(dot(a, b) / (norm[i] * norm[j])).toFixed(3)));
}

// cached hardware snapshot (chip lookup shells out once; refined by detectHardware() below).
const _ramGB = Math.round(os.totalmem() / 2 ** 30);
let HW = { chip: null, platform: process.platform, arch: os.arch(), cores: os.cpus()?.length || null, ramGB: _ramGB, usableGB: Math.round(_ramGB * (process.platform === "darwin" ? 0.72 : 0.75)) };
detectHardware().then((hw) => { HW = hw; });

// ---- single LLM slot (chat + bench share one warm model to cap RAM) ----
// One global mutex serializes every op that touches the shared slot (load/unload/completion), so a
// chat arriving mid-benchmark can't unload the model out from under the running loop.
let modelLock = Promise.resolve();
function runExclusive(fn) {
  const next = modelLock.then(fn, fn);
  // keep the chain alive even if fn throws (swallow here; caller gets the real rejection)
  modelLock = next.then(() => {}, () => {});
  return next;
}
let llm = { tag: null, modelId: null };
function loadTag(src, modelType, cfg) { return src + "|" + modelType + "|" + JSON.stringify(cfg || {}); }
// Generic loader for ANY modality. One shared slot (chat + capabilities) keeps RAM capped: loading a
// capability model unloads the previous one. modelType is the engine string for that modality.
async function ensureLoaded(src, modelType, cfg, onLoadProgress) {
  if (!src) throw new Error("no model source");
  const tag = loadTag(src, modelType, cfg);
  if (llm.tag === tag && llm.modelId) return llm.modelId;
  if (llm.modelId) { try { await unloadModel({ modelId: llm.modelId, clearStorage: false }); } catch {} llm = { tag: null, modelId: null }; }
  // First load of a split-layout model (FLUX) downloads multi-GB companions inside loadModel, before
  // any generation progressStream exists. Relay download progress so the UI never looks frozen.
  const opts = { modelSrc: src, modelType, modelConfig: cfg || {} };
  if (typeof onLoadProgress === "function") opts.onProgress = onLoadProgress;
  const modelId = await loadModel(opts);
  llm = { tag, modelId };
  return modelId;
}
// Chat/bench loader: resolve a local .gguf by key or explicit path, then load as an LLM.
async function ensureModel(key, localPath, loadCfg) {
  const src = localPath || (modelByKey(key, HW)?.path) || key;
  if (!src) throw new Error("unknown model: " + key);
  if (!/\.gguf$/i.test(src)) throw new Error("not a .gguf model: " + src);
  if (!fs.existsSync(src)) throw new Error("file not found: " + src);
  return ensureLoaded(src, LLM_TYPE, { device: "gpu", ctx_size: 4096, reasoning_budget: 0, ...(loadCfg || {}) });
}

// Run one completion; prefer the SDK's own stats over wall-clock (TTFT / tok/s / token counts / device).
async function runOnce(modelId, history, onToken, gen) {
  const t0 = Date.now();
  let wallTtft = null, text = "";
  const run = completion({ modelId, history, stream: true, generationParams: gen || undefined });
  for await (const ev of run.events) {
    if (ev.type === "contentDelta") { if (wallTtft === null) wallTtft = Date.now() - t0; text += ev.text; if (onToken) onToken(ev.text); }
  }
  let final = {}; try { final = await run.final; } catch {}
  const totalMs = Date.now() - t0;
  const stats = (final && final.stats) || {};
  const content = (final && final.contentText) || text;
  const genTok = stats.generatedTokens != null ? stats.generatedTokens : (content ? Math.max(1, Math.round(content.length / 4)) : 0);
  const promptTok = stats.promptTokens != null ? stats.promptTokens : 0;
  const ttft = stats.timeToFirstToken != null ? +stats.timeToFirstToken.toFixed(1) : (wallTtft != null ? wallTtft : totalMs);
  let tokPerSec;
  if (stats.tokensPerSecond != null) tokPerSec = +stats.tokensPerSecond.toFixed(1);
  else if (genTok > 0 && wallTtft != null) tokPerSec = +(genTok / (Math.max(1, totalMs - ttft) / 1000)).toFixed(1);
  else tokPerSec = 0;
  const prefillTokPerSec = promptTok > 0 && ttft > 0 ? +(promptTok / (ttft / 1000)).toFixed(1) : 0;
  const device = stats.backendDevice || "?";
  return { text: content, ttft, totalMs, genTok, promptTok, tokPerSec, prefillTokPerSec, device };
}

// ---- benchmark suite ----
// Each prompt carries an optional `predict` cap (creative/long tasks need room to finish); when
// absent, cfg.maxTokens applies. Categories mirror the local-reasoning bench we built in bench/.
const REASONING = `Solve these 5 problems. For each, show brief steps, then end the line with "ANSWER: <value>".
1. A train leaves town A at 60 mph toward town B, 300 miles away. At the same moment another train leaves B toward A at 40 mph. A bird starts at A and flies at 90 mph back and forth between the trains until they meet. How far does the bird fly in total?
2. How many positive integers less than 1000 are divisible by neither 5 nor 7?
3. What is the sum of all two-digit numbers whose digits add up to 9?
4. What is the smallest positive integer n such that n! is divisible by 1000?
5. If 3 cats catch 3 mice in 3 minutes, how many cats are needed to catch 100 mice in 100 minutes?`;
const PROMPTS = {
  short:    { id: "short",    label: "Short answer", cat: "text",      text: "In one sentence, what is a vector database?" },
  explain:  { id: "explain",  label: "Explanation",  cat: "text",      text: "Explain how LoRA fine-tuning works, in about 120 words." },
  longform: { id: "longform", label: "Long-form",    cat: "text",      text: "Write a ~250-word overview of on-device AI: what it is, the main benefits, the trade-offs, and three concrete use cases." },
  story:    { id: "story",    label: "Creative story (~2k words)", cat: "creative", render: "text", predict: 3000, text: "Write a complete short story of about 1500 words titled 'The Last Lighthouse Keeper of Cygnus Station'. Give it a clear beginning, middle, and end, with vivid description and real dialogue. Write the full story now." },
  reason:   { id: "reason",   label: "Reasoning (5 problems)", cat: "reasoning", predict: 2048, text: REASONING, answers: [270, 686, 486, 15, 3] },
  math:     { id: "math",     label: "Math word problem", cat: "reasoning", text: "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost? Show your steps.", answers: [0.05] },
  code:     { id: "code",     label: "Code", cat: "code", text: "Write a JavaScript function that returns the nth Fibonacci number using memoization. Include a one-line usage example." },
  svg:      { id: "svg",      label: "Creative SVG (T-rex knitting)", cat: "creative", render: "svg", predict: 3000, text: "Output ONLY a single self-contained SVG image (start with <svg ...> including a viewBox, end with </svg>) of a Tyrannosaurus Rex knitting a wool sweater with knitting needles. Colorful, recognizable, a little funny. No explanation, SVG markup only." },
  anim:     { id: "anim",     label: "HTML animation (walking robot)", cat: "creative", render: "html", predict: 4000, text: "Output ONLY a single self-contained HTML document (inline CSS + JS, no external libraries) that animates a small robot with a head, torso, two arms and two legs doing a continuous walking cycle across a simple landscape (sky, sun/clouds, grass). No explanation, HTML only." },
};
const PROMPT_SETS = {
  quick:    { label: "Quick",     ids: ["short", "explain"] },
  standard: { label: "Standard",  ids: ["short", "explain", "longform"] },
  reasoning:{ label: "Reasoning", ids: ["reason", "math"] },
  creative: { label: "Creative",  ids: ["svg", "anim", "story"] },
  code:     { label: "Code",      ids: ["code", "svg"] },
  thorough: { label: "Thorough",  ids: ["short", "explain", "longform", "reason", "code", "svg"] },
};
const DEFAULT_CFG = { promptSet: "standard", runs: 2, maxTokens: 256 };
function normCfg(c) {
  c = c || {};
  const promptSet = PROMPT_SETS[c.promptSet] ? c.promptSet : DEFAULT_CFG.promptSet;
  const runs = Math.min(5, Math.max(1, Math.round(+c.runs || DEFAULT_CFG.runs)));
  const maxTokens = Math.min(1024, Math.max(32, Math.round(+c.maxTokens || DEFAULT_CFG.maxTokens)));
  return { promptSet, runs, maxTokens };
}
const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
function pctile(a, p) {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  if (s.length === 1) return s[0];
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  if (lo === hi) return s[lo];
  const f = idx - lo;
  return s[lo] * (1 - f) + s[hi] * f;
}
// Correctness scoring for prompts with known answers. Prefer values after an "ANSWER:" marker (the
// reasoning prompt asks for them); else scan all numbers. Lenient tolerance so a right answer counts
// even amid reasoning text. This is a heuristic signal, not a strict grader.
function scoreAnswers(text, answers) {
  const t = String(text || "");
  // number = int / decimal / leading-dot, comma-grouped. $ and whitespace stay OUTSIDE the group so
  // "$0.05" and ".05" both parse (a $ inside the group made parseFloat return NaN).
  const NUM = "(-?(?:[0-9][0-9,]*(?:\\.[0-9]+)?|\\.[0-9]+))";
  const grab = (re) => [...t.matchAll(re)].map((m) => parseFloat(m[1].replace(/,/g, ""))).filter(Number.isFinite);
  const marked = grab(new RegExp("ANSWER:\\s*\\$?\\s*" + NUM, "gi"));
  const pool = marked.length ? marked : grab(new RegExp("\\$?\\s*" + NUM, "g"));
  let correct = 0;
  for (const a of answers) {
    const tol = Math.abs(a) < 1 ? 0.001 : 0.5;
    if (pool.some((n) => Math.abs(n - a) <= tol)) correct++;
  }
  return { correct, total: answers.length };
}
async function runBench(key, localPath, cfg, onProgress) {
  cfg = normCfg(cfg);
  const prompts = PROMPT_SETS[cfg.promptSet].ids.map((id) => PROMPTS[id]);
  const modelId = await ensureModel(key, localPath);
  onProgress?.({ phase: "warming up" });
  await runOnce(modelId, [{ role: "user", content: "Say hello." }], null, { predict: 16, temp: 0 });
  const runs = [];
  const creative = []; // captured outputs for creative prompts, so the UI can render + compare them
  let done = 0; const total = prompts.length * cfg.runs;
  let device = "?";
  for (const p of prompts) {
    // A prompt's own predict cap wins (creative/reasoning need room); else the run's maxTokens.
    const gen = { predict: p.predict || cfg.maxTokens, temp: 0 };
    for (let i = 0; i < cfg.runs; i++) {
      onProgress?.({ phase: `${p.label} (run ${i + 1}/${cfg.runs})`, done, total });
      const r = await runOnce(modelId, [{ role: "user", content: p.text }], null, gen);
      device = r.device !== "?" ? r.device : device;
      const sc = p.answers ? scoreAnswers(r.text, p.answers) : null; // correctness for prompts with ground truth
      // keep the first run's raw output for creative prompts (svg/html/text) - the whole point is to compare results
      if (p.cat === "creative" && i === 0) creative.push({ id: p.id, label: p.label, kind: p.render || "text", text: r.text });
      runs.push({ prompt: p.id, label: p.label, ttft: r.ttft, tokPerSec: r.tokPerSec, prefillTokPerSec: r.prefillTokPerSec, genTok: r.genTok, promptTok: r.promptTok, totalMs: r.totalMs, correct: sc ? sc.correct : null, scorable: sc ? sc.total : null });
      done++;
    }
  }
  const ttfts = runs.map((r) => r.ttft), tps = runs.map((r) => r.tokPerSec), prefills = runs.map((r) => r.prefillTokPerSec).filter(Boolean);
  const meta = modelByKey(key, HW);
  // Correctness aggregate over runs that have ground-truth answers (reasoning/math).
  const scored = runs.filter((r) => r.scorable);
  const answerScore = scored.length
    ? { correct: scored.reduce((s, r) => s + r.correct, 0), total: scored.reduce((s, r) => s + r.scorable, 0), runs: scored.length }
    : null;
  return {
    model: meta?.name || (localPath ? path.basename(localPath) : key), key,
    quant: meta?.quant || "local", sizeMB: meta?.sizeMB || 0, device,
    chip: HW.chip, ramGB: HW.ramGB, date: new Date().toISOString().slice(0, 10),
    cfg, promptSetLabel: PROMPT_SETS[cfg.promptSet].label,
    avgTtftMs: Math.round(avg(ttfts)), p50TtftMs: Math.round(pctile(ttfts, 50)), p95TtftMs: Math.round(pctile(ttfts, 95)),
    avgTokPerSec: +avg(tps).toFixed(1), p50TokPerSec: +pctile(tps, 50).toFixed(1), p95TokPerSec: +pctile(tps, 95).toFixed(1), bestTokPerSec: +Math.max(...tps).toFixed(1),
    avgPrefillTokPerSec: +avg(prefills).toFixed(1),
    totalGenTok: runs.reduce((s, r) => s + r.genTok, 0),
    answerScore,
    creative,
    runsPerPrompt: cfg.runs, runs,
  };
}
async function runCompare(models, cfg, onProgress) {
  cfg = normCfg(cfg);
  const reports = [], failed = [];
  for (let i = 0; i < models.length; i++) {
    const m = models[i];
    const name = modelByKey(m.key, HW)?.name || m.key;
    onProgress?.({ model: name, modelIndex: i, modelTotal: models.length });
    try {
      const rep = await runBench(m.key, m.localPath, cfg, (pr) => onProgress?.({ model: name, modelIndex: i, modelTotal: models.length, ...pr }));
      reports.push(rep);
    } catch (e) {
      failed.push({ model: name, error: String(e?.message || e) });
    }
  }
  if (!reports.length) throw new Error("all models failed: " + failed.map((f) => `${f.model} (${f.error})`).join("; "));
  return {
    kind: "compare", chip: HW.chip, ramGB: HW.ramGB, date: new Date().toISOString().slice(0, 10),
    cfg, promptSetLabel: PROMPT_SETS[cfg.promptSet].label, reports, failed,
  };
}

// ---- sdk info (current vs latest) ----
async function sdkInfo() {
  const current = SdkMgr.currentVersion();
  const latest = await SdkMgr.latestVersion();
  return { current, latest, updateAvailable: !!(current && latest && current !== latest), pkg: "@qvac/sdk", snippetTarget: current };
}

// ---- http (static) ----
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json" };
const server = http.createServer((req, res) => {
  try {
    let p = decodeURIComponent((req.url || "/").split("?")[0]);
    if (p === "/") p = "/index.html";
    const file = path.resolve(path.join(PUBLIC, path.normalize(p).replace(/^(\.\.[/\\])+/, "")));
    const inside = file === PUBLIC || file.startsWith(PUBLIC + path.sep);
    if (!inside || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end("not found"); return; }
    res.writeHead(200, { "Content-Type": MIME[path.extname(file)] || "application/octet-stream" });
    fs.createReadStream(file).pipe(res);
  } catch { try { res.writeHead(400); res.end("bad"); } catch {} }
});

// ---- ws router ----
// Reject cross-origin WS handshakes. Binding to 127.0.0.1 does NOT stop a random web page the user
// visits from opening ws://127.0.0.1:3045 (WS is exempt from CORS), which would hand a drive-by page
// our privileged ops (sdk.update, downloads, folder writes). Only same-origin / non-browser (no
// Origin header, e.g. curl) is allowed.
function originAllowed(origin) {
  if (!origin) return true; // non-browser client (curl, native) sends no Origin
  try {
    const h = new URL(origin).hostname;
    return h === "127.0.0.1" || h === "localhost" || h === "[::1]" || h === "::1";
  } catch { return false; }
}
const wss = new WebSocketServer({
  server,
  verifyClient: (info) => originAllowed(info.req.headers.origin),
  maxPayload: 60 * 2 ** 20, // bound frame size (images/audio go up to ~40 MB decoded); rejects absurd payloads
});
wss.on("connection", (ws) => {
  const send = (o) => { try { ws.send(JSON.stringify(o)); } catch {} };
  const downloads = new Map(); // op id -> requestId, so a client can cancel its own downloads
  const promptSets = Object.entries(PROMPT_SETS).map(([k, v]) => ({
    key: k, label: v.label, count: v.ids.length,
    prompts: v.ids.map((id) => ({ id, label: PROMPTS[id].label, cat: PROMPTS[id].cat, text: PROMPTS[id].text })),
  }));

  send({
    type: "hello",
    models: scanModels(HW), folders: getFolders(), capabilities: CAPABILITIES,
    modelPicks: MODEL_PICKS, ttsLangs: TTS_LANGS, bergLangs: BERG_LANGS,
    hw: HW, promptSets, defaultCfg: DEFAULT_CFG, modelsDir: DEFAULT_MODELS_DIR,
    sdkCurrent: SdkMgr.currentVersion(),
  });
  // async fills: exact chip + sdk latest
  detectHardware().then((hw) => { HW = hw; send({ type: "hw", hw }); });
  sdkInfo().then((s) => send({ type: "sdk", sdk: s })).catch(() => {});

  ws.on("message", async (raw) => {
    let m; try { m = JSON.parse(raw); } catch { return; }
    const reply = (data) => send({ type: "reply", id: m.id, data });
    const fail = (error) => send({ type: "reply", id: m.id, error: String(error?.message || error) });
    try {
      switch (m.op) {
        case "models": return reply({ models: scanModels(HW) });
        case "models.rescan": return reply({ models: scanModels(HW), folders: getFolders() });
        case "folders.add": return reply({ folders: addFolder(m.path), models: scanModels(HW) });
        case "folders.remove": return reply({ folders: removeFolder(m.path), models: scanModels(HW) });
        case "models.search": {
          const rows = await searchRegistry({ query: m.query, modality: m.modality }, HW);
          return reply({ rows, total: rows.length });
        }
        case "models.download": {
          const handle = startDownload(m.entry, (pct, downloaded, total) =>
            send({ type: "download.progress", id: m.id, pct, downloaded, total }));
          downloads.set(m.id, handle.requestId);
          send({ type: "download.start", id: m.id, requestId: handle.requestId });
          try {
            await handle.promise;
            downloads.delete(m.id);
            return reply({ done: true, models: scanModels(HW) }); // refresh so the model is warm-loadable
          } catch (e) {
            downloads.delete(m.id);
            return fail(e);
          }
        }
        case "download.cancel": {
          const rid = downloads.get(m.targetId);
          if (rid) { cancelDownload(rid); downloads.delete(m.targetId); }
          return reply({ cancelled: !!rid });
        }
        case "models.fit": return reply({ fit: fitVerdict(m.sizeBytes, HW, m.ctxSize) });
        case "sdk.info": return reply({ sdk: await sdkInfo() });
        case "sdk.update": {
          const before = SdkMgr.currentVersion();
          send({ type: "sdk.log", id: m.id, line: "Starting update..." });
          const res = await SdkMgr.runUpdate(m.version, (line) => send({ type: "sdk.log", id: m.id, line }));
          const info = await sdkInfo();
          // Only prompt a restart if the module on disk actually changed.
          const changed = res.ok && before !== info.current;
          if (res.ok && !changed) send({ type: "sdk.log", id: m.id, line: `Already on ${info.current}, no change.` });
          return reply({ ok: res.ok, code: res.code, sdk: info, restartRequired: changed });
        }
        case "sdk.restart": { reply({ restarting: true }); setTimeout(() => SdkMgr.restartSelf(), 150); return; }
        case "chat": {
          const r = await runExclusive(async () => {
            const modelId = await ensureModel(m.key, m.localPath, m.loadCfg);
            send({ type: "chat.start", id: m.id });
            return runOnce(modelId, m.history || [{ role: "user", content: m.message }], (t) => send({ type: "chat.token", id: m.id, text: t }), m.gen);
          });
          const meta = modelByKey(m.key, HW);
          const modelName = meta ? `${meta.name} · ${meta.quant}` : (m.localPath ? path.basename(m.localPath) : m.key);
          return reply({ text: r.text, model: modelName, ttft: r.ttft, tokPerSec: r.tokPerSec, prefillTokPerSec: r.prefillTokPerSec, genTok: r.genTok, promptTok: r.promptTok, device: r.device, totalMs: r.totalMs, code: codeFor(m) });
        }
        case "embed": {
          const texts = (m.texts || []).map((t) => String(t || "").trim()).filter(Boolean);
          if (!m.src || texts.length < 1) return fail("pick a model and enter at least one text");
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.llamacppEmbedding || "llamacpp-embedding", {});
            const t0 = Date.now();
            const out = await embed({ modelId, text: texts });
            return { vecs: out.embedding, ms: Date.now() - t0 };
          });
          const dim = r.vecs[0]?.length || 0;
          return reply({ dim, count: texts.length, ms: r.ms, texts, matrix: cosineMatrix(r.vecs), embPerSec: +(texts.length / Math.max(0.001, r.ms / 1000)).toFixed(1), code: codeFor(m) });
        }
        case "tts": {
          const text = String(m.text || "").trim();
          if (!m.src || !text) return fail("pick a voice model and enter text");
          const engine = m.engine === "chatterbox" ? "chatterbox" : "supertonic";
          // TTS_LANGS is supertonic's set; for chatterbox pass the language through and let the SDK validate.
          const language = engine === "supertonic" ? (TTS_LANGS.includes(m.language) ? m.language : "en") : String(m.language || "en");
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.ttsGgml || "tts-ggml", { ttsEngine: engine, language });
            const t0 = Date.now();
            const res = textToSpeech({ modelId, text });
            const samples = [];
            for await (const s of res.bufferStream) samples.push(s); // stream defaults to true -> PCM here
            if (!samples.length) { try { const b = await res.buffer; if (Array.isArray(b)) for (const x of b) samples.push(x); } catch {} } // fallback if a future SDK flips the default
            return { samples, ms: Date.now() - t0 };
          });
          const sr = TTS_SR[engine] || 44100;
          const seconds = +(r.samples.length / sr).toFixed(2);
          const rtf = r.ms > 0 ? +(seconds / (r.ms / 1000)).toFixed(2) : 0;
          return reply({ wavB64: wavFromPcm16(r.samples, sr), sampleRate: sr, samples: r.samples.length, seconds, ms: r.ms, rtf, code: codeFor(m) });
        }
        case "transcribe": {
          if (!m.src || !m.b64) return fail("pick a model and upload an audio file");
          let ext = path.extname(String(m.filename || "")).toLowerCase();
          if (!AUDIO_EXTS.includes(ext)) return fail(`unsupported audio format (${ext || "none"}); use ${AUDIO_EXTS.join(", ")}`);
          if ((m.b64 || "").length > MAX_B64) return fail("audio too large (40 MB cap)");
          const buf = Buffer.from(m.b64, "base64");
          const tmp = path.join(os.tmpdir(), `qvac-stt-${process.pid}-${crypto.randomBytes(6).toString("hex")}${ext}`);
          fs.writeFileSync(tmp, buf, { flag: "wx" });
          try {
            const r = await runExclusive(async () => {
              const modelId = await ensureLoaded(m.src, MODEL_TYPES?.parakeetTranscription || "parakeet-transcription", {});
              const t0 = Date.now();
              const text = await transcribe({ modelId, audioChunk: tmp });
              return { text, ms: Date.now() - t0 };
            });
            const seconds = wavSeconds(buf);
            const rtf = seconds && r.ms > 0 ? +(seconds / (r.ms / 1000)).toFixed(2) : null;
            return reply({ text: r.text, ms: r.ms, seconds, rtf, code: codeFor(m) });
          } finally { try { fs.unlinkSync(tmp); } catch {} }
        }
        case "translate": {
          const from = String(m.from || "").toLowerCase(), to = String(m.to || "").toLowerCase();
          if (!from || !to || !String(m.text || "").trim()) return fail("pick source + target languages and enter text");
          if (from === to) return fail("pick two different languages");
          // direct Bergamot pair if it exists, else pivot through English (from->en then en->to).
          let src, cfg;
          const direct = bergConst(from, to);
          if (direct) { src = direct.src; cfg = { engine: "Bergamot", from, to }; }
          else {
            const a = bergConst(from, "en"), b = bergConst("en", to);
            if (from !== "en" && to !== "en" && a && b) { src = a.src; cfg = { engine: "Bergamot", from, to, pivotModel: { modelSrc: b.src } }; }
            else return fail(`no translation path for ${from} -> ${to}`);
          }
          m.src = src; // let the "Show the code" snippet reference the resolved model constant
          m._pivotSrc = cfg.pivotModel ? cfg.pivotModel.modelSrc : null; // so the snippet shows pivotModel too
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(src, MODEL_TYPES?.nmtcppTranslation || "nmtcpp-translation", cfg);
            const t0 = Date.now();
            const tr = translate({ modelId, text: String(m.text), modelType: "nmt", stream: false });
            return { text: String(await tr.text), ms: Date.now() - t0 };
          });
          return reply({ text: r.text, ms: r.ms, code: codeFor(m) });
        }
        case "diffusion": {
          if (!m.src || !String(m.prompt || "").trim()) return fail("pick a model and enter a prompt");
          const size = Math.min(768, Math.max(128, Math.round((+m.size || 512) / 8) * 8)); // diffusion requires multiple-of-8 dims
          const steps = Math.min(50, Math.max(1, Math.round(+m.steps || 20)));
          const r = await runExclusive(async () => {
            const onLoad = (p) => send({ type: "load.progress", id: m.id, pct: p && p.percentage, downloaded: p && p.downloaded, total: p && p.total });
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.sdcppGeneration || "sdcpp-generation", { device: "gpu", ...(DIFFUSION_LOAD_CFG[m.src] || {}) }, onLoad);
            const t0 = Date.now();
            const res = diffusion({ modelId, prompt: String(m.prompt), negative_prompt: m.negative || undefined, width: size, height: size, steps, seed: m.seed != null && m.seed !== "" ? +m.seed : undefined });
            for await (const t of res.progressStream) send({ type: "gen.progress", id: m.id, step: t.step, total: t.totalSteps });
            const outs = await res.outputs;
            return { img: Buffer.from(outs[0]).toString("base64"), ms: Date.now() - t0 };
          });
          return reply({ imgB64: r.img, ms: r.ms, seconds: +(r.ms / 1000).toFixed(2), stepsPerSec: +(steps / (r.ms / 1000)).toFixed(2), size, code: codeFor(m) });
        }
        case "upscale": {
          if (!m.src || !m.imageB64) return fail("pick a model and upload an image");
          if (m.imageB64.length > MAX_B64) return fail("image too large (40 MB cap)");
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.sdcppGeneration || "sdcpp-generation", { mode: "upscale" });
            const t0 = Date.now();
            const res = upscale({ modelId, image: Buffer.from(m.imageB64, "base64") });
            const outs = await res.outputs;
            return { img: Buffer.from(outs[0]).toString("base64"), ms: Date.now() - t0 };
          });
          return reply({ imgB64: r.img, ms: r.ms, seconds: +(r.ms / 1000).toFixed(2), code: codeFor(m) });
        }
        case "see":
        case "ocr": {
          if (!m.src || !m.mmproj || !m.imageB64) return fail("pick a model and upload an image");
          if (m.imageB64.length > MAX_B64) return fail("image too large (40 MB cap)");
          const prompt = m.op === "ocr"
            ? "Transcribe all text in this image exactly, preserving line breaks. Output only the text."
            : (String(m.question || "").trim() || "Describe this image in detail.");
          const tmp = writeTempImage(m.imageB64, m.filename);
          try {
            const r = await runExclusive(() => runVlm(m.src, m.mmproj, tmp, prompt, (t) => send({ type: "see.token", id: m.id, text: t })));
            return reply({ ...r, code: codeFor(m) });
          } finally { try { fs.unlinkSync(tmp); } catch {} }
        }
        case "rag": {
          const docs = (m.docs || []).map((d) => String(d || "").trim()).filter(Boolean);
          const query = String(m.query || "").trim();
          if (!m.src || docs.length < 1 || !query) return fail("need a model, at least one document, and a question");
          // process-unique workspace (client reqId resets per connection) + close-with-delete in finally.
          // ragIngest leaves the workspace OPEN; ragDeleteWorkspace throws while it's open, so use
          // ragCloseWorkspace({deleteOnClose:true}) which releases it and removes it on disk.
          const ws = `playground-${process.pid}-${++ragSeq}`;
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.llamacppEmbedding || "llamacpp-embedding", {});
            try {
              const t0 = Date.now();
              await ragIngest({ modelId, documents: docs, workspace: ws });
              const ingestMs = Date.now() - t0;
              const t1 = Date.now();
              const hits = await ragSearch({ modelId, query, topK: Math.min(5, docs.length), workspace: ws });
              const searchMs = Date.now() - t1;
              return { hits: hits.map((h) => ({ text: h.content || h.text || "", score: +(h.score ?? h.similarity ?? 0).toFixed(3) })), ingestMs, searchMs };
            } finally { try { await ragCloseWorkspace({ workspace: ws, deleteOnClose: true }); } catch {} }
          });
          return reply({ hits: r.hits, ingestMs: r.ingestMs, searchMs: r.searchMs, docCount: docs.length, code: codeFor(m) });
        }
        case "classify": {
          if (!m.src) return fail("no image-classification model is available on this SDK build");
          if (!m.imageB64) return fail("upload an image");
          if (m.imageB64.length > MAX_B64) return fail("image too large (40 MB cap)");
          const r = await runExclusive(async () => {
            const modelId = await ensureLoaded(m.src, MODEL_TYPES?.ggmlClassification || "ggml-classification", {});
            const t0 = Date.now();
            const out = await classify({ modelId, image: Buffer.from(m.imageB64, "base64"), topK: Math.min(10, Math.max(1, +m.topK || 5)) });
            return { out, ms: Date.now() - t0 };
          });
          return reply({ labels: r.out, ms: r.ms });
        }
        case "visualCompare": {
          // Same prompt/image -> N models -> a set of visual outputs the UI turns into a branded sheet.
          const modality = m.modality === "upscale" ? "upscale" : "image";
          const models = (m.models || []).filter((x) => x && x.src);
          if (models.length < 1) return fail("pick at least one model");
          if (modality === "image" && !String(m.prompt || "").trim()) return fail("enter a prompt");
          if (modality === "upscale" && !m.imageB64) return fail("upload an image");
          if (m.imageB64 && m.imageB64.length > MAX_B64) return fail("image too large (40 MB cap)");
          const size = Math.min(768, Math.max(128, Math.round((+m.size || 512) / 8) * 8)); // multiple-of-8
          const steps = Math.min(50, Math.max(1, Math.round(+m.steps || 20)));
          const results = [], failed = [];
          await runExclusive(async () => {
            for (let i = 0; i < models.length; i++) {
              const mm = models[i];
              send({ type: "vc.progress", id: m.id, model: mm.name, i, total: models.length });
              try {
                if (modality === "image") {
                  const onLoad = (p) => send({ type: "vc.load", id: m.id, model: mm.name, pct: p && p.percentage, downloaded: p && p.downloaded, total: p && p.total });
                  const modelId = await ensureLoaded(mm.src, MODEL_TYPES?.sdcppGeneration || "sdcpp-generation", { device: "gpu", ...(DIFFUSION_LOAD_CFG[mm.src] || {}) }, onLoad);
                  const t0 = Date.now();
                  const res = diffusion({ modelId, prompt: String(m.prompt), width: size, height: size, steps, seed: m.seed != null && m.seed !== "" ? +m.seed : undefined });
                  for await (const _ of res.progressStream) { /* drain */ }
                  const outs = await res.outputs; const ms = Date.now() - t0;
                  results.push({ name: mm.name, imgB64: Buffer.from(outs[0]).toString("base64"), ms, metric: `${(ms / 1000).toFixed(1)}s`, sub: `${(steps / (ms / 1000)).toFixed(1)} steps/s` });
                } else {
                  const modelId = await ensureLoaded(mm.src, MODEL_TYPES?.sdcppGeneration || "sdcpp-generation", { mode: "upscale" });
                  const t0 = Date.now();
                  const res = upscale({ modelId, image: Buffer.from(m.imageB64, "base64") });
                  const outs = await res.outputs; const ms = Date.now() - t0;
                  results.push({ name: mm.name, imgB64: Buffer.from(outs[0]).toString("base64"), ms, metric: `${(ms / 1000).toFixed(1)}s`, sub: "4x upscale" });
                }
              } catch (e) { failed.push({ name: mm.name, error: String(e?.message || e) }); }
            }
          });
          if (!results.length) return fail("all models failed: " + failed.map((f) => `${f.name} (${f.error})`).join("; "));
          return reply({ modality, prompt: m.prompt || null, size, steps, results, failed, chip: HW.chip, ramGB: HW.ramGB, date: new Date().toISOString().slice(0, 10) });
        }
        case "bench": {
          const report = await runExclusive(() => runBench(m.key, m.localPath, m.cfg, (pr) => send({ type: "bench.progress", id: m.id, ...pr })));
          return reply({ report });
        }
        case "compare": {
          const models = (m.models || []).filter((x) => x && x.key);
          if (models.length < 2) return fail("compare needs at least 2 models");
          const result = await runExclusive(() => runCompare(models, m.cfg, (pr) => send({ type: "bench.progress", id: m.id, ...pr })));
          return reply({ result });
        }
        default: return fail("unknown op: " + m.op);
      }
    } catch (e) { fail(e); }
  });
});

// ---- listen (retry a beat on EADDRINUSE during a self-restart handover) ----
function listen(attempt = 0) {
  server.once("error", (e) => {
    if (e.code === "EADDRINUSE" && process.env.QVAC_RESTART_WAIT && attempt < 20) {
      setTimeout(() => listen(attempt + 1), 300);
    } else { console.error(`[playground] listen failed: ${e.message}`); process.exit(1); }
  });
  server.listen(PORT, "127.0.0.1", () => console.log(`[playground] http://localhost:${PORT}  (SDK ${SdkMgr.currentVersion()})`));
}
listen();
