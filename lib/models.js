// Model manager: configurable scan folders, local scan (all modalities), registry discover/search,
// and download-with-progress. Loading is always by absolute file path (we never repoint the SDK's
// own corestore at a foreign dir - we just scan extra folders and load the .gguf we find).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { downloadAsset, modelRegistryList, cancel } from "@qvac/sdk";
import { fitVerdict } from "./fit.js";

const HOME = os.homedir();
export const DEFAULT_MODELS_DIR = path.join(HOME, ".qvac", "models");
const CONFIG_PATH = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "config.json");

// ---- config (scanned folders) ----
// ~/.qvac/models is always scanned (it is where SDK downloads land) and is not removable.
function loadConfig() {
  try { return JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8")); } catch { return {}; }
}
function saveConfig(cfg) {
  // Surface write failures: addFolder/removeFolder must not report success on a silent no-op.
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2));
}
export function getFolders() {
  const cfg = loadConfig();
  const extra = Array.isArray(cfg.folders) ? cfg.folders : [];
  // de-dupe, drop the default (always prepended), keep only real dirs
  const seen = new Set([DEFAULT_MODELS_DIR]);
  const out = [{ path: DEFAULT_MODELS_DIR, pinned: true, exists: dirExists(DEFAULT_MODELS_DIR) }];
  for (const f of extra) {
    const abs = path.resolve(expandHome(f));
    if (seen.has(abs)) continue;
    seen.add(abs);
    out.push({ path: abs, pinned: false, exists: dirExists(abs) });
  }
  return out;
}
export function addFolder(dir) {
  const abs = path.resolve(expandHome(String(dir || "").trim()));
  if (!abs) throw new Error("empty path");
  if (!dirExists(abs)) throw new Error("not a folder: " + abs);
  if (abs === DEFAULT_MODELS_DIR) return getFolders(); // already pinned
  const cfg = loadConfig();
  const folders = Array.isArray(cfg.folders) ? cfg.folders : [];
  if (!folders.map((f) => path.resolve(expandHome(f))).includes(abs)) folders.push(abs);
  saveConfig({ ...cfg, folders });
  return getFolders();
}
export function removeFolder(dir) {
  const abs = path.resolve(expandHome(String(dir || "").trim()));
  const cfg = loadConfig();
  const folders = (Array.isArray(cfg.folders) ? cfg.folders : []).filter((f) => path.resolve(expandHome(f)) !== abs);
  saveConfig({ ...cfg, folders });
  return getFolders();
}
const expandHome = (p) => (p && p.startsWith("~") ? path.join(HOME, p.slice(1)) : p);
const dirExists = (p) => { try { return fs.statSync(p).isDirectory(); } catch { return false; } };

// ---- modality routing (filename heuristics; registry `addon` is authoritative when downloading) ----
const CATALOG = [
  { name: "Qwen3 0.6B", id: "Qwen3-0.6B" }, { name: "Qwen3 1.7B", id: "Qwen3-1.7B" },
  { name: "Qwen3 4B", id: "Qwen3-4B" }, { name: "Qwen3 8B", id: "Qwen3-8B" },
  { name: "Llama 3.2 1B", id: "Llama-3.2-1B" }, { name: "BitNet b1.58 3B", id: "bitnet" },
];
const QUANT_RE = /(Q4_K_XL|Q4_K_M|Q4_K_S|Q5_K_M|Q5_K_S|Q6_K|Q8_0|Q4_0|Q4_1|Q5_0|Q5_1|Q2_K|Q3_K_M|Q3_K_L|TQ2_0|TQ1_0|IQ[0-9][A-Z0-9_]*|BF16|F16|F32|q4|q8)/i;
// Modality by filename fragment. Order matters: check specific engines before the generic LLM fallback.
const MODALITY_RE = [
  ["embeddings", /embed|nomic|\bbge\b|gte[-_]|e5[-_]/i],
  ["tts", /supertonic|chatterbox|piper|kokoro|oute|\btts\b|duration_predictor|vector_estimator/i],
  ["whisper", /whisper|ggml-(tiny|base|small|medium|large)/i],
  ["parakeet", /parakeet/i],
  ["diffusion", /stable[-_]?diffusion|\bsd[-_]|flux|unet|\bvae\b|diffusion_pytorch|umt5|wan2/i],
  ["ocr", /\bocr\b|doctr|crnn|easyocr|craft/i],
  ["vla", /\bvla\b|smolvla|openvla/i],
  ["nmt", /bergamot|nmt|translation|opus[-_]?mt/i],
  ["vision", /mmproj|siglip|\bclip\b/i], // projectors: paired with a VLM, not standalone-chat
];
export function classifyModality(file) {
  for (const [mod, re] of MODALITY_RE) if (re.test(file)) return mod;
  if (/\.gguf$/i.test(file)) return "llm";
  return "other";
}

function prettyName(file) {
  let n = file.replace(/^[0-9a-f]{8,}_/i, "").replace(/\.(gguf|bin|safetensors|onnx|pth)$/i, "");
  const cat = CATALOG.find((m) => new RegExp(m.id.replace(/[.]/g, "\\."), "i").test(n));
  const q = (n.match(QUANT_RE) || [])[0] || "?";
  if (cat) return { name: cat.name, quant: q };
  let name = q !== "?" ? n.slice(0, n.toUpperCase().indexOf(q.toUpperCase())) : n;
  name = name.replace(/[-_]+$/g, "").replace(/[-_]+/g, " ").trim();
  return { name: name || n, quant: q };
}

const LOADABLE_RE = /\.gguf$/i; // what loadModel can take by path today (keep scope to gguf)

// Scan every configured folder for loadable models, dedupe by name+quant+modality, attach fit verdict.
export function scanModels(hw) {
  const folders = getFolders();
  const seen = new Set(), out = [];
  for (const folder of folders) {
    if (!folder.exists) continue;
    let files = [];
    try { files = fs.readdirSync(folder.path); } catch { continue; }
    for (const f of files) {
      if (!LOADABLE_RE.test(f)) continue;
      if (/-(\d{4,5})-of-(\d{4,5})/i.test(f)) continue; // shard fragment, not a standalone loadable model
      const modality = classifyModality(f);
      const { name, quant } = prettyName(f);
      const dedup = (name + "|" + quant + "|" + modality).toLowerCase();
      if (seen.has(dedup)) continue;
      seen.add(dedup);
      const abs = path.join(folder.path, f);
      let sizeBytes = 0; try { sizeBytes = fs.statSync(abs).size; } catch {}
      out.push({
        key: abs, name, quant, modality,
        sizeBytes, sizeMB: Math.round(sizeBytes / 2 ** 20),
        file: f, path: abs, folder: folder.path, cached: true,
        fit: hw ? fitVerdict(sizeBytes, hw) : null,
      });
    }
  }
  return out.sort((a, b) => a.sizeMB - b.sizeMB);
}
export const modelByKey = (key, hw) => scanModels(hw).find((m) => m.key === key);

// ---- registry discover ----
let registryCache = null, registryCachedAt = 0;
export async function getRegistry(force) {
  const FRESH = 10 * 60 * 1000;
  if (!force && registryCache && Date.now() - registryCachedAt < FRESH) return registryCache;
  const list = await modelRegistryList();
  registryCache = list; registryCachedAt = Date.now();
  return list;
}
// A registry row is a "primary" downloadable artifact (vs a shard piece / index / companion a
// non-dev should never pick on its own). We hide: index blobs (.tensors), per-shard files past
// the first (-00002-of-00005 ...), projector companions (mmproj), and zero-size metadata.
function isPrimaryArtifact(m) {
  const id = String(m.modelId || m.name || "");
  if (!m.expectedSize) return false;                 // metadata / index blobs
  if (/\.tensors$/i.test(id)) return false;          // sharded-weights index
  if (/mmproj|projector/i.test(id)) return false;    // VLM companion, not standalone
  // Hide sharded models entirely. Downloading by the shard-1 registry path is not guaranteed to
  // pull its siblings, so a "Download" on a shard could fetch an unloadable fragment. Single-file
  // GGUFs cover the common case; multi-file shard-set download is a follow-up.
  if (/-(\d{4,5})-of-(\d{4,5})/i.test(id)) return false;
  return true;
}
// Clean a registry modelId/name into something legible: drop hash prefix, extension, shard suffix.
function cleanRegistryName(m) {
  let n = String(m.name || m.modelId || "");
  return n.replace(/^[0-9a-f]{8,}_/i, "")
    .replace(/-(\d{4,5})-of-(\d{4,5})/i, "")
    .replace(/\.(gguf|safetensors|onnx|bin|pth|tensors)$/i, "")
    .trim();
}

// Search the registry, optionally filtered by modality (registry `addon`) and a free-text query.
// Returns normalized rows the UI can render + a fit verdict per row.
// The raw model filenames already on disk (hash prefix stripped), so Discover can flag models the
// user already has and skip a pointless re-download.
function localModelIds() {
  const ids = new Set();
  for (const folder of getFolders()) {
    if (!folder.exists) continue;
    let files = []; try { files = fs.readdirSync(folder.path); } catch { continue; }
    for (const f of files) if (/\.gguf$/i.test(f)) ids.add(f.replace(/^[0-9a-f]{8,}_/i, "").toLowerCase());
  }
  return ids;
}

export async function searchRegistry({ query, modality } = {}, hw) {
  const list = await getRegistry(false);
  const local = localModelIds();
  // Token search: every whitespace-separated term must appear (so "qwen3 0.6b" matches "Qwen3-0.6B").
  const terms = String(query || "").trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (m) => {
    if (!terms.length) return true;
    const hay = `${m.name} ${m.registryPath} ${m.params} ${m.quantization}`.toLowerCase();
    return terms.every((t) => hay.includes(t));
  };
  const rows = list
    .filter(isPrimaryArtifact)
    .filter((m) => (!modality || modality === "all" ? true : (m.addon === modality)))
    .filter(matches)
    .map((m) => ({
      name: cleanRegistryName(m),
      modelId: m.modelId,
      registryPath: m.registryPath,
      registrySource: m.registrySource,
      addon: m.addon,
      engine: m.engine,
      quant: m.quantization || "?",
      params: m.params || "",
      sizeBytes: m.expectedSize || 0,
      sizeMB: m.expectedSize ? Math.round(m.expectedSize / 2 ** 20) : 0,
      src: `registry://${m.registrySource}/${m.registryPath}`,
      fit: hw ? fitVerdict(m.expectedSize, hw) : null,
      installed: local.has(String(m.modelId || "").toLowerCase()),
    }));
  // The registry mirrors the same model as several artifacts (an index blob + real weights, hf + s3).
  // Collapse by name+quant+source, keeping the largest (the real weights beat a tiny index blob).
  const best = new Map();
  for (const r of rows) {
    const k = `${r.name}|${r.quant}|${r.registrySource}`.toLowerCase();
    const prev = best.get(k);
    if (!prev || r.sizeBytes > prev.sizeBytes) best.set(k, r);
  }
  return [...best.values()].sort((a, b) => a.sizeMB - b.sizeMB);
}

// ---- download with progress ----
// entry: a registry row (has src/registryPath/registrySource) OR { url } for a pasted HF/HTTP/Hyperdrive URL.
// onProgress(pct, downloaded, total). Returns a handle exposing requestId + the promise.
// Allowed download schemes. registry:// for SDK models; https/http for HuggingFace + mirrors;
// hyper/pear for Hyperdrive (P2P). file:// and everything else are refused so neither a pasted URL
// NOR a scripted entry.src can turn into a local-file read.
const DOWNLOAD_SCHEMES = /^(registry|https?|hyper|pear):/i;
export function startDownload(entry, onProgress) {
  let assetSrc;
  if (entry && entry.url) {
    assetSrc = String(entry.url).trim();
  } else if (entry && (entry.src || entry.registryPath)) {
    // downloadAsset keeps only `src` off the descriptor (the server re-derives checksum/blobs from
    // the registry by this path), and its addon enum rejects "other" - so pass the plain src string.
    assetSrc = entry.src || `registry://${entry.registrySource}/${entry.registryPath}`;
  } else {
    throw new Error("nothing to download");
  }
  // Validate the RESOLVED src, so both the pasted-URL and the entry.src paths are gated.
  if (!DOWNLOAD_SCHEMES.test(assetSrc)) throw new Error("unsupported download scheme (use registry / https / hyper / pear): " + assetSrc);
  const op = downloadAsset({
    assetSrc,
    onProgress: (p) => { try { onProgress?.(p.percentage, p.downloaded, p.total); } catch {} },
  });
  return { requestId: op.requestId, promise: op };
}
export const cancelDownload = (requestId) => { try { return cancel({ requestId }); } catch (e) { return null; } };
