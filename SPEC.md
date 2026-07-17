# QVAC Playground - Spec (LLM Lab v2)

> **What this is.** The plan to finish `test/25-llm-lab` and turn it from an LLM-only chat+benchmark
> tool into **the UI of the QVAC SDK**: a full local playground where an AI-familiar (non-dev) user can
> download models, run every SDK capability from the browser, see live metrics, and copy the exact
> code that produced each result. 100% on-device. No build step.
>
> **Why it matters (positioning).** This is column B from the accessibility audit: a *UI of the SDK*,
> not a product built on top of it (that is qv.ac). It is the top-of-funnel for SDK adoption
> (KPIs: npm downloads + GitHub stars + dev adoption). qv.ac hides the SDK; the Playground *exposes*
> it, then hands the user the code. The benchmark is a first-class pillar, not a side feature: it is
> the shareable, viral surface (report cards) that neither Ollama nor LM Studio produce.
>
> Status: **planning**. Author handoff doc. Last updated 2026-07-17.

---

## 0. Requirements (Thomas, 2026-07-17)

The five explicit asks for this finish, and where each is specced:

1. **Download models from the UI** by browsing what the registry offers. → §5 (Discover + download-with-progress), P1.
2. **Point at a custom folder** where I store my models (not only `~/.qvac/models`). → §5 (Model locations), P1.
3. **Add more modalities** (beyond LLM chat). → §4 (capability rail, all 12), P3/P4.
4. **Hardware check** if possible, reusing the *Can I Run It?* work. → §5 (Fit check), P1.
5. **Download the SDK from the UI, and update it from the UI.** → §5b (SDK management), P1.

All five are load-bearing for the "UI of the SDK" positioning; none require new SDK features (verified
against the installed 0.13.5 exports).

---

## 1. Current state (honest inventory)

Location: `test/25-llm-lab/`, port **3045**. Node `http` + `ws`, zero frontend deps, no bundler.

```
25-llm-lab/
  server.js         264 lines. WS ops: models | chat | bench | compare. Single model slot.
  public/
    index.html      69 lines.  2 tabs: Playground, Benchmark.
    app.js          262 lines. WS client, chat stream, bench UI, PNG export, copy report.
    app.css         73 lines.  dark theme.
  bench/            offline benchmark scripts + ground-truth harness (the reasoning bench work).
  README.md
```

What it already does well (keep all of this):
- Scans `~/.qvac/models`, dedupes by name+quant, filters out non-LLM ggufs, smallest first.
- Chat with **live metrics read from the SDK's own stats** (not wall-clock guesses): TTFT,
  decode tok/s, prefill tok/s, generated/prompt token counts, **GPU/CPU device badge**.
- Benchmark: prompt sets (quick/standard/thorough), runs/prompt, maxTokens cap, warmup run,
  linear-interpolated percentiles (p50/p95), single-model card **and** N-model compare.
- Shareable output: 1200x675 branded **PNG** + copy report text / Markdown table.
- Hardware line (chip + RAM), path-traversal-safe static server, bind to 127.0.0.1.

### What is missing to be "the UI of the SDK"
1. **Only 1 of 12 modalities.** LLM chat only. Non-LLM files are explicitly filtered out.
2. **No model download / management in the UI.** Reads only what you already have; the only
   escape hatch is typing a local `.gguf` path.
3. **No "show the code" bridge.** The single feature that converts a click into `npm install`.
4. **No hardware-fit prediction** ("will this model run on my machine?").
5. **No inference params UI.** `reasoning_budget` is hardcoded `0`, `ctx_size` fixed `4096`,
   no temp/system-prompt/seed control.
6. **Benchmark is LLM-only** (tok/s). Other modalities need their own metrics.
7. **Bug:** `server.js` loads with `modelType: "llm"` which is **deprecated**. Must be
   `"llamacpp-completion"` (see §9).

---

## 2. Target vision (one screen, in words)

A local web app the user opens at `localhost:3045`. Top: a **model bar** (pick / download / "fits your
machine?"). Left: a **capability rail** with one entry per SDK feature. Center: the **workbench** for the
selected capability (inputs, run button, streamed output, live metrics). Docked right or bottom: a
**"Show the code"** panel that always displays the exact `loadModel(...)` + `<capability>(...)` calls that
produced what is on screen, copyable, runnable after `npm install @qvac/sdk`. A separate **Benchmark**
mode reuses the same capabilities to produce shareable report cards.

Three jobs, in priority order:
1. **Try** every SDK capability with zero code.
2. **Understand** performance on *my* hardware (live metrics + benchmark).
3. **Adopt**: copy the code, `npm install`, ship it.

---

## 3. Architecture

Keep the stack: Node `http` + `ws`, static `public/`, no build. It is a feature, not a limitation
(part of the "runnable in 60s" story).

```
server.js
  ├─ static server (unchanged, path-safe)
  ├─ ws router  ── ops below
  ├─ model manager   (NEW: list local + registry search + download-with-progress + fit check)
  ├─ session manager (NEW: one loaded model per modality slot; load-time config aware)
  └─ capability handlers (one per SDK function; each returns output + metrics + a code snippet)
```

### WS op contract (superset of today's)
| op | in | out (stream + final) |
|---|---|---|
| `hello` | - | local models, registry featured list, hardware, capabilities catalog, defaults |
| `models.local` | - | scan of `~/.qvac/models` |
| `models.search` | `{query, modality}` | `modelRegistrySearch` / `modelRegistryList` results |
| `models.download` | `{ref}` | progress events (bytes/total) then `done`; uses `download*WithStats` |
| `models.fit` | `{ref}` | `{verdict: fits|tight|no, reason}` from hardware detector |
| `chat` | `{modelRef, history, params}` | token stream + metrics (as today) |
| `embed` | `{modelRef, texts}` | vectors + dim + ms |
| `transcribe` | `{modelRef, audioRef, lang}` | text (+ segments if streaming) + RTF |
| `tts` | `{modelRef, text, voice, lang}` | audio blob + RTF + duration |
| `translate` | `{modelRef, text, from, to}` | text + ms/sentence |
| `diffusion` | `{modelRef, prompt, params}` | image blob + s/image + steps/s |
| `upscale` | `{imageRef, params}` | image blob + s + scale |
| `classify` | `{modelRef, imageRef}` | labels+confidence + ms |
| `ocr` | `{imageRef}` | text blocks + boxes + ms |
| `rag` | `{workspace, op:ingest|search, ...}` | ingested count / hits + ms |
| `finetune` | `{baseRef, dataset, params}` | progress (loss/step) + adapter path (long job) |
| `bench` / `compare` | `{modality, models, cfg}` | per-modality report(s) (see §7) |
| `cancel` | `{id}` | calls SDK `cancel({requestId})` |

Every capability handler also returns a `code` string (the snippet, see §6) so the frontend never
hand-builds SDK code (single source of truth = server, which knows the real args it used).

### Model/session rules (respect SDK reality)
- **`reasoning_budget`, `temp`, `seed`, `ctx_size`, `device` are LOAD-time `modelConfig`.** Changing any
  of them requires an unload+reload. The params UI must make this explicit (a "reload to apply" state
  on load-time params vs live params like `predict`/stop). Do not pretend temp is per-request.
- Keep **one loaded model per modality slot** (chat, diffusion, tts, ...). Loading a second model in the
  same slot unloads the first (as today). This caps RAM. Show which slots are warm.
- Unique **kvCache per turn** for tool calls or the model loops (known gotcha). Cap tool hops.
- `responseFormat: json_schema` cannot combine with `tools` (known SDK constraint) - surface, don't crash.

---

## 4. The capability rail (the 12 modalities as tabs)

Each capability tab has the same skeleton: **inputs → Run → streamed output → metric strip → Show the
code**. Group them so a non-dev sees intent, not API names.

**Text**
- **Chat** (`completion`): system prompt, history, streaming. Params: temp, top_p, predict, stop,
  reasoning_budget (Qwen thinking toggle), ctx_size. Metrics: TTFT, decode tok/s, prefill tok/s, device.
- **Embeddings** (`embed`): paste 1..N texts → vectors; show dim; a tiny cosine-similarity matrix so the
  result is legible to a non-dev ("these two sentences are 0.87 similar"). Metric: embeddings/s.
- **RAG** (`ragIngest`/`ragSearch` + workspaces): drop files → ask a question → show retrieved chunks
  and the grounded answer. Metric: ingest time, search time, hit count.

**Audio**
- **Transcribe** (`transcribe`/`transcribeStream`): upload audio or record; language is set at load time
  (Whisper: one model per language; Parakeet: multilingual). Output: text (+ live segments). Metric: RTF
  (audio-seconds / wall-seconds), device.
- **Speak** (`tts`): text → audio; voice + language pickers. **Language is a LOAD-time config** and the
  spoken-language set is version-gated (re-read `text-to-speech.d.ts` for the installed SDK; do not
  hardcode a list). Metric: RTF, output duration.
- **Translate** (`translate`): text + from/to (Bergamot / Mozilla - always credit). Metric: ms/sentence.

**Vision / Image**
- **Generate** (`diffusion`): prompt (+ optional reference images for multi-image conditioning), steps,
  size, seed, optional inline `upscale`. Output: image. Metric: s/image, steps/s, device.
- **Upscale** (`upscale`): drop an image → RealESRGAN. Metric: s, scale factor.
- **Classify** (`classify`): drop an image → top-k labels + confidence (MobileNetV3). Metric: ms.
- **OCR** (`ocr`): drop an image → text blocks with boxes overlaid on the image. Metric: ms.
- **See** (`completion` with a VLM, SmolVLM2 / Qwen3-VL): image + question → answer. Metric: TTFT, tok/s.

**Advanced (behind an "Advanced" divider)**
- **Fine-tune** (`finetune`): pick base + a small dataset → train a LoRA adapter, live loss/step,
  pause/resume, adapter path out. Clearly labeled long/heavy. Reuse learnings from the S0 finetune work.
- **BCI** (`bciTranscribe*`): keep as a labeled demo/curiosity, not a primary tab.

Capabilities the installed SDK does not expose stay hidden (feature-detect exports at boot; only render
tabs whose functions exist). This keeps the UI honest across SDK versions.

---

## 5. Model management (locations + download + fit)

The biggest single unlock for non-devs. Today you must already own the gguf, and only `~/.qvac/models`
is scanned. Covers requirements 1, 2, 4.

### Model locations (req 2)
- Today `MODELS_DIR` is hardcoded to `~/.qvac/models`. Make it a **list of scanned folders**, editable
  from the UI (add folder / remove folder), persisted to a small local config file
  (`~/.qvac-playground.json` or `test/25-llm-lab/config.json`).
- `~/.qvac/models` is always in the list (it is where SDK downloads land) and cannot be removed, but the
  user can add their own folders (external SSD, a shared models dir, etc.).
- The scan (dedupe by name+quant, size, modality routing) runs across all configured folders. Show which
  folder each model came from.
- Downloads still land in `~/.qvac/models` (the SDK's cache) unless a target folder is chosen; keep the
  SDK's corestore/registry cache untouched (do not point the SDK at a foreign dir - just *scan* extra
  folders for loadable ggufs and load them by absolute path, which already works today).

### Discover + download (req 1)
- **Discover tab**: `modelRegistrySearch` / `modelRegistryList` → a grid of models with size, modality,
  quant, and a fit badge (see below). Also allow pasting a HuggingFace / P2P (Hyperdrive) URL.
- **Download with real progress**: use the `download*WithStats` variants (`downloadModelFromHttpWithStats`,
  `downloadModelFromHyperdriveWithStats`, `downloadModelFromRegistryWithStats`) to stream bytes/total to
  the UI. This directly fixes the known "silent ~700MB P2P download looks hung" friction. Show a cancel
  button (wire to SDK `cancel` / `cleanupDownloads` where applicable).
- After a download completes, refresh the local scan so the model appears immediately, warm-loadable.

### Fit check (req 4)
- **"Can I run this?"** per model, reusing the hardware-detection logic already built for *Can I Run It?*
  (`docs/projects/can-i-run-it/`): chip (exact), VRAM / unified memory, RAM, cores. Port the detector,
  do not reinvent it.
- Verdict per model: **fits / tight / won't load**, with the reason (e.g. "Metal ~26-27GB cap; Q6
  borderline", "Q8 won't fit on 36GB"). Show it both in Discover (before download - saves a 20GB
  pointless pull) and in Local (before load - prevents the OOM-then-reboot first experience).
- Base the estimate on file size + quant + a headroom factor for KV cache at the chosen ctx_size; the
  Can-I-Run-It project already encodes these ceilings - reuse its tables.

---

## 5b. SDK management: download + update from the UI (req 5)

The Playground is a live, running example of the SDK, so it should also *manage the SDK itself* -
letting the user get it and keep it current without touching a terminal. This reinforces the adoption
loop: the "Show the code" panel tells you to `npm install @qvac/sdk`, and the app can do exactly that.

What the UI shows:
- **Current SDK version** (read from `node_modules/@qvac/sdk/package.json`) vs **latest on npm**
  (query the npm registry: `https://registry.npmjs.org/@qvac/sdk` → `dist-tags.latest`). Show an
  "update available" state when they differ.
- **Install / update button**: runs `npm install @qvac/sdk@<version>` **in the recipe dir with
  `--no-workspaces`** (25-llm-lab is a workspace member; a plain install would churn the whole `test/`
  workspace - see gotcha in §9). Stream npm output to the UI.
- **Restart required**: a running Node process keeps the old SDK in memory. After a bump the server MUST
  restart to load the new module (recurring gotcha: a browser reload is not enough). The UI should
  either trigger a clean server restart (re-exec self) or show a clear "SDK updated - restart the
  server, then reload" banner. Do not silently continue on the old version.
- **On major bumps** (e.g. 0.13.x → 0.14.x): `modelType` semantics change (must equal the constant's
  `.engine`). The boot-time feature-detect (§3) + capability-gated tabs must re-run after restart so the
  UI and the "Show the code" snippets stay correct for the installed version. Surface the version the
  snippets target.

Guardrails:
- Never run arbitrary npm commands from the UI - only the fixed `@qvac/sdk` install/update, version
  pinned or `@latest`. No free-text package field.
- Keep it local-only (bound to 127.0.0.1, as the whole app is). This is a personal tool, but shelling
  out to npm is still a privileged action - scope it tightly.
- Show the exact command before running it (transparency + it teaches the terminal-averse user what the
  one-liner actually is).

> Note on "download the SDK": for this Node app, that means installing the `@qvac/sdk` npm package the
> app runs on. If Thomas also wants a **"scaffold a starter project"** button (generate a tiny folder
> with `package.json` + the copied snippet, ready to `npm install && node index.js`), that is a natural
> extension of the "Show the code" bridge - flag as a P2 stretch, confirm scope before building.

---

## 6. The "Show the code" bridge (the SDK-adoption mechanism)

This is what makes it a UI *of the SDK* rather than yet another local app. Non-negotiable feature.

- A persistent panel (dock right, collapsible) that always shows the **exact** SDK calls behind the
  current screen: the `import`, the `loadModel({...})` with the real `modelSrc`/`modelType`/`modelConfig`
  used, and the `<capability>({...})` call with the real args.
- The server owns snippet generation (it knows the real args), returns it as `code` per op, so the UI
  never drifts from actual behavior. One templated generator per capability.
- Buttons: **Copy**, and a header line "Runs after `npm install @qvac/sdk`".
- Correctness matters more than anywhere else (this is public-facing code): use the **non-deprecated**
  `modelType` (the constant's `.engine` on 0.14.x: `llamacpp-completion` / `tts-ggml` /
  `parakeet-transcription`, etc.), real named model constants where they exist, and the flat API only
  (never `QVAC.init()` / `qvac.X.load()` - those are hallucinations).

---

## 7. Benchmark v2 (first-class, multimodal, shareable)

Keep the whole existing LLM benchmark (prompt sets, runs, percentiles, warmup, compare, PNG, copy). Then:

- **Per-modality metrics** (not everything is tok/s):
  - LLM: decode tok/s (avg/p50/p95/peak), prefill tok/s, TTFT (avg/p95), device. (as today)
  - Diffusion: s/image, steps/s, at fixed steps+size+seed.
  - TTS: RTF, audio-seconds/wall-second.
  - STT: RTF (+ optional WER if a reference transcript is given).
  - Embeddings: embeddings/s, dim.
  - Translate: ms/sentence.
- **Always read the SDK's own stats** when present; fall back to wall-clock only when a field is missing
  (the existing runOnce discipline - extend it per modality).
- **Fair-run rules baked in**: warmup not counted, `temp: 0` / fixed seed where determinism matters,
  greedy decoding for reasoning comparisons (the bench harness already learned this - see
  `bench/` + the local-reasoning findings). State the config on the card so results are reproducible.
- **Report card** per modality: reuse the 1200x675 branded PNG; add the hardware line (chip/RAM) and
  the exact run config. This is the social/Reddit/X artifact - it must look on-brand (Geist, acqua
  #16E3C1 accent, near-black) and carry a small "measured on-device with QVAC" mark.
- **Compare mode** across models on the same machine (keep), plus a "compare quants of one model" preset
  (Q4 vs Q6 vs Q8) - a very shareable, very QVAC comparison.
- No silent caps: if a model is skipped (won't fit / failed to load), show it in the card, don't hide it.

---

## 8. Distribution

- **Now**: stays a recipe on port 3045, launchable via the recipe-dashboard (8200) and `.claude/launch.json`.
  Keep server default, `PORTS.md`, and launch.json in sync.
- **Later (optional, high leverage for non-devs)**: package as a standalone macOS `.app`/`.dmg` the same
  way Voice Relay was done (trim SDK to darwin-arm64, bundle official node + static ffmpeg, ad-hoc sign,
  run-in-place). That turns this from "a recipe devs run" into "a download an AI-familiar person opens" -
  i.e. it graduates the same artifact from column B toward a level-4 entry point without becoming qv.ac.
  Out of scope for the first finish; note it as the follow-on.

---

## 9. Known SDK constraints to respect (do not relearn the hard way)

- `modelType: "llm"` is **deprecated** → `"llamacpp-completion"`; on 0.14.x `modelType` must equal the
  model constant's `.engine`. Decide SDK target first (see §11).
- `reasoning_budget` / `temp` / `seed` / `ctx_size` / `device` are **load-time** `modelConfig`; reload to change.
- TTS spoken-language set is version-gated and grows per SDK version; re-read `text-to-speech.d.ts`,
  never hardcode. Wrong language = "American-accented French" symptom → reload TTS in the target language.
- Whisper: language set at load, one model per language, no auto-detect. Parakeet: multilingual.
- `responseFormat: json_schema` cannot combine with `tools`.
- Unique `kvCache` per turn for tool calls (or the model loops); cap tool hops.
- P2P model download is silent by default → always drive `download*WithStats` for progress.
- **Bumping the SDK from the UI**: install with `npm install --no-workspaces` (this recipe is a `test/`
  workspace member; a plain install churns the whole workspace). The install kills running workers, and
  the Node server MUST be **restarted** to pick up the new module - a browser reload is not enough.
- Do not repoint the SDK at a foreign models dir; scan extra folders yourself and load by absolute path.
- Bind to `127.0.0.1` only (as today). Local-only app, no external exposure.

---

## 10. Non-goals

- Not a cloud service, not multi-user, not auth. Local single-user.
- Not qv.ac: it does **not** try to be a smart assistant that does tasks for you. It exposes primitives.
- No browser-native runtime (the SDK has none). "Web UI" = local server + browser client.
- Not a coding agent (that is a separate vertical).

---

## 11. Build phases (milestones)

Ship in vertical slices; each phase is independently demoable/shippable.

- **P0 - Correctness + SDK target.** Fix `modelType` deprecation; decide+align SDK version (current 0.13.5
  vs target 0.14.1 per the SDK-target memo) and switch to `.engine` modelType if bumping. Feature-detect
  exports at boot. Regression-check chat + existing benchmark. (Small, do first.)
- **P1 - Model + SDK management (reqs 1,2,4,5).** Configurable model folders (req 2) + Discover
  (registry search / URL) + download-with-progress (req 1) + fit check reusing the Can-I-Run-It detector
  (req 4) + SDK version display / install / update-from-UI with restart handling (req 5, §5b). Route
  local non-LLM files to their modality. This phase alone removes the biggest non-dev blockers.
- **P2 - Show the code.** Server-owned snippet generator per capability + the dock panel + copy. Wire it
  to the two capabilities that already exist (chat) first, then extend as capabilities land.
- **P3 - Capability rail, text+image batch.** Add Embeddings, RAG, Diffusion, Upscale, Classify, OCR,
  VLM See. Each: inputs → run → output → metric strip → code. (Highest visible payoff.)
- **P4 - Audio.** Transcribe, Speak (TTS), Translate. Handle the language load-time reload UX.
- **P5 - Benchmark v2.** Per-modality metrics + branded cards + quant-compare preset.
- **P6 - Advanced.** Fine-tune (LoRA, long-job UX), BCI demo.
- **P7 - Package.** Optional `.dmg` (Voice-Relay recipe), demo video, public repo.

Each phase closes with the standing triple-review pass (correctness / security / integration) per the
project rules, and a session log in `docs/sessions/`.

---

## 12. Naming

Current internal name "LLM Lab" undersells it once it is multimodal. Proposed public name:
**QVAC Playground** (tab title, header, PNG mark). Keep the folder `test/25-llm-lab` and port 3045 to
avoid churn; rename only the user-facing strings. Confirm with Thomas before the public rename.
