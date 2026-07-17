# QVAC Playground

The UI of the [QVAC SDK](https://www.npmjs.com/package/@qvac/sdk). Open it in a browser and run
every on-device AI capability the SDK exposes: chat, embeddings, RAG, speech-to-text, text-to-speech,
translation, image generation, upscaling, vision (VLM), and OCR. Benchmark models into shareable
cards, check what fits your machine, download models from the registry, and copy the exact SDK code
behind every result. **100% on-device. Nothing leaves the machine. No build step.**

Node `http` + `ws`, zero frontend dependencies, one `npm install`.

> Positioning: this is a *UI of the SDK*, not a product built on top of it. It is the top-of-funnel
> for SDK adoption: try any capability with zero code, understand performance on your own hardware,
> then copy the code and `npm install`.

## Run

```bash
npm install
npm start          # http://localhost:3045   (override with PORT=…)
```

First launch scans `~/.qvac/models` for models you already have. Use the **Models** tab to download
more from the registry with live progress.

## What it does

### Playground (chat)
Pick a local LLM, chat, and every reply shows live metrics read from the SDK's own stats (not
wall-clock guesses): TTFT, decode tok/s, prefill tok/s, token count, and a GPU/CPU device badge.
Multi-turn history, markdown rendering, and the model used are shown under each reply.

### Explore (the capability rail)
One workbench per SDK capability: inputs, run, output, a metric strip, and a "Show the code" panel.

| Group | Capability | Status |
|---|---|---|
| Text | **Chat** (`completion`) | live |
| Text | **Embeddings** (`embed`) | live, with a cosine-similarity matrix |
| Text | **RAG** (`ragIngest`/`ragSearch`) | live, ranked retrieval |
| Audio | **Transcribe / STT** (`transcribe`, Parakeet multilingual) | live, RTF metric |
| Audio | **Speak / TTS** (`textToSpeech`, Supertonic, 31 languages) | live, RTF metric |
| Audio | **Translate** (`translate`, Bergamot from Mozilla) | live, any language pair via English pivot |
| Image | **Generate** (`diffusion`, Stable Diffusion 2.1 / SDXL) | live |
| Image | **Upscale** (`upscale`, RealESRGAN 4x) | live, before/after info |
| Image | **See / VLM** (`completion` + mmproj, Qwen3-VL / SmolVLM2) | live |
| Image | **OCR** (multimodal model) | live |
| Image | **Classify** (`classify`) | wired; no classification model in the registry on this SDK build |
| Advanced | **Fine-tune** (`finetune`) | info panel (long/heavy job; guided flow is on the roadmap) |

Every capability loads by a curated SDK model constant so multi-file model sets (TTS, diffusion, VLM)
resolve all their components. Only capabilities whose functions exist in the installed SDK are shown
(feature-detected at boot), so the UI stays honest across SDK versions.

### Benchmark
- **LLM speed cards**: decode tok/s (avg/p50/p95/peak), prefill tok/s, TTFT, device. Prompt sets
  (quick / standard / reasoning / creative / code / thorough), configurable runs and token cap,
  warmup not counted, greedy decoding for determinism.
- **Reasoning correctness**: the reasoning and math prompts carry ground-truth answers, so the card
  shows how many the model got right (e.g. "4/6 answers correct"), not just how fast it ran.
- **Visual comparison** (image generation / upscale): run the same prompt or image through several
  models and get a **branded, share-ready PNG** with the QVAC mark, per-model outputs, metrics, and
  the exact run config.

### Models
- **Discover**: browse the QVAC registry filtered by modality, with a "fits your machine?" badge
  *before* you download, models you already have flagged as on-disk, download with real byte-level
  progress (`downloadAsset`) and cancel. Paste a HuggingFace / Hyperdrive / HTTP URL too.
- **On this machine**: everything scanned, grouped by modality, with size and fit verdict.
- **Scan folders**: `~/.qvac/models` is always scanned; add your own folders (external SSD, a shared
  dir). The SDK's corestore is never repointed; extra folders are just scanned and loaded by path.

### SDK management
Shows the installed `@qvac/sdk` version vs npm `latest`, and installs/updates it from the UI
(`npm install @qvac/sdk@<version> --no-workspaces`, streamed, with an automatic server restart).

### Show the code
A collapsible panel behind every capability and chat reply shows the exact SDK snippet that produced
what is on screen: the `import`, the `loadModel({...})` with the real `modelType`/constant/config, and
the `<capability>({...})` call with the real args. The server owns snippet generation, so it never
drifts from actual behavior. Copy, `npm install @qvac/sdk`, ship.

## Architecture

```
server.js          http (static) + ws router + benchmark suite + feature-detect at boot
lib/hardware.js    exact server-side hardware (chip / RAM / cores / usable memory)
lib/fit.js         "can I run this?" verdict (fits / tight / won't fit)
lib/models.js      scan folders, registry discover/search, download-with-progress
lib/sdk.js         SDK version display + install/update + restart
public/            index.html + app.js + app.css (no framework, no bundler)
```

One loaded model at a time (a single slot, serialized by a mutex) caps RAM. Bound to `127.0.0.1`
only, with a WebSocket Origin allowlist so a stray web page cannot reach the local privileged ops.

## Known SDK notes (0.15.0)
- **OCR**: the dedicated `ggml-ocr` engine cannot load any registry model on 0.15.0 (it opens the
  ONNX detectors as GGUF). Playground routes OCR through the multimodal OCR model instead. Full
  reproducible report: [`docs/sdk-bugs/qvac-ocr-bug-0.15.0.html`](docs/sdk-bugs/qvac-ocr-bug-0.15.0.html)
  and [`docs/sdk-bugs/ocr-repro.mjs`](docs/sdk-bugs/ocr-repro.mjs).
- **FLUX.2 Klein**: fails to create a diffusion context even with its VAE on 0.15.0, so image
  generation offers Stable Diffusion 2.1 and SDXL (both load standalone).

## Known issues / priority fixes (queued, not yet done)

1. **Explore tab restructure**: the capability side-rail renders mis-positioned (looks centered,
   not flush left). Bigger ask: fold the capability rail into the Playground tab instead of a
   separate Explore tab.
2. **Visual-compare sheet crops images wrong**: `buildVisualSheetSVG` forces a square clip with
   `preserveAspectRatio="xMidYMid slice"`, cropping non-square sources (seen on the upscale demo,
   text cut off on the sides). Use "meet" (letterbox) or size cells to the source aspect ratio.
3. **Chat needs a Clear button** to wipe the conversation history and reset the message list.
4. **Creative LLM benchmark doesn't show outputs**: SVG/HTML-animation/story prompts only report
   speed metrics, never the generated SVG/HTML - defeats the point of a creative bench (comparing
   quality/output, like visual-compare does for images).

## Roadmap (remaining)
- **Multimodal benchmark metrics**: per-modality speed cards for TTS/STT (RTF), embeddings
  (embeddings/s), translate (ms/sentence), reusing the branded-shareable framework.
- **Benchmark manager**: add/edit/save custom prompts, save results across runs, pick which metrics
  to measure.
- **Dual Playground**: send the same prompt to two models side by side.
- **Video generation comparison**: text-to-video (WAN 2.1) into the visual-comparison framework.
- **Fine-tune**: a guided LoRA flow (pick base + dataset, live loss, adapter out).
- **Package**: optional standalone macOS `.app`/`.dmg` for non-developers.

## License
MIT. Built with the QVAC SDK.
