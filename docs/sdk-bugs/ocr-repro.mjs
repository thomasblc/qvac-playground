// Minimal reproduction: dedicated OCR engine (ggml-ocr) cannot load on @qvac/sdk 0.15.0.
// Run from inside a recipe that has @qvac/sdk installed:  node ocr-repro.mjs
// Needs any text image at /tmp/qvac_text.png.
import * as SDK from "@qvac/sdk";
const { loadModel, unloadModel, ocr, completion, MODEL_TYPES } = SDK;
const IMG = "/tmp/qvac_text.png";
const log = (s) => console.log(s);
async function tryLoad(label, modelSrc, modelType, modelConfig) {
  try {
    const id = await loadModel({ modelSrc, modelType, modelConfig: modelConfig || {} });
    try { const b = await ocr({ modelId: id, image: IMG }).blocks; log(`  ${label}: LOADED, ocr blocks=${b.length}`); }
    catch (e) { log(`  ${label}: LOADED but ocr() FAILED -> ${e.message}`); }
    await unloadModel({ modelId: id, clearStorage: false });
  } catch (e) { log(`  ${label}: LOAD FAILED -> ${e.message}`); }
}
log(`@qvac/sdk MODEL_TYPES.ocr = ${MODEL_TYPES.ocr}  (canonical engine)\n`);
log("Dedicated OCR engine (ggml-ocr) — every documented usage:");
await tryLoad("A recognizer GGUF alone (per ocr() @example)", SDK.OCR_DOCTR.src, MODEL_TYPES.ggmlOcr);
await tryLoad("B GGUF recognizer + ONNX detector",           SDK.OCR_DOCTR.src, MODEL_TYPES.ggmlOcr, { detectorModelSrc: SDK.OCR_DETECTOR_DB_MOBILENET_V3_LARGE.src });
await tryLoad("C ONNX recognizer + ONNX detector",           SDK.OCR_RECOGNIZER_CRNN_MOBILENET_V3_SMALL.src, MODEL_TYPES.ggmlOcr, { detectorModelSrc: SDK.OCR_DETECTOR_DB_MOBILENET_V3_LARGE.src });
await tryLoad("D legacy modelType 'onnx-ocr'",               SDK.OCR_RECOGNIZER_CRNN_MOBILENET_V3_SMALL.src, "onnx-ocr", { detectorModelSrc: SDK.OCR_DETECTOR_DB_MOBILENET_V3_LARGE.src });
log("\nWorkaround — multimodal OCR model via completion + image attachment:");
try {
  const id = await loadModel({ modelSrc: SDK.OCR_0_6B_MULTIMODAL_Q4_K_M.src, modelType: MODEL_TYPES.llamacppCompletion, modelConfig: { ctx_size: 4096, projectionModelSrc: SDK.MMPROJ_OCR_0_6B_MULTIMODAL_F16.src } });
  const run = completion({ modelId: id, history: [{ role: "user", content: "Transcribe all text in this image exactly.", attachments: [{ path: IMG }] }], stream: true });
  let t = ""; for await (const ev of run.events) if (ev.type === "contentDelta") t += ev.text;
  log(`  OCR_0_6B_MULTIMODAL: WORKS -> ${JSON.stringify(t.trim())}`);
  await unloadModel({ modelId: id, clearStorage: false });
} catch (e) { log(`  workaround FAILED -> ${e.message}`); }
process.exit(0);
