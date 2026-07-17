// "Can I run this model?" verdict. Ported from the Can-I-Run-It engine (docs/projects/can-i-run-it):
// keep it CONSERVATIVE - a wrong "fits" (OOM then reboot) is worse than a cautious "tight".
// We know the machine exactly (hardware.js), so the only estimate is weights + KV-cache overhead.

const GiB = 2 ** 30;

// Runtime + KV-cache overhead on top of raw weights at a modest context. Matches the 1.2x the
// Can-I-Run-It engine uses; grows a little with context length (KV cache scales with ctx_size).
function overheadFor(ctxSize) {
  const ctx = ctxSize || 4096;
  // 1.2 baseline at 4k, adding ~0.05 per extra 4k of context (KV cache). Capped so it stays sane.
  return Math.min(1.6, 1.2 + Math.max(0, (ctx - 4096) / 4096) * 0.05);
}

// verdict: "fits" | "tight" | "no". sizeBytes = the model file size (expectedSize from the registry,
// or the on-disk size for a local file). hw = detectHardware() result.
export function fitVerdict(sizeBytes, hw, ctxSize) {
  if (!sizeBytes || !hw?.usableGB) return { verdict: "unknown", reason: "size or hardware unknown", needGB: null };
  const sizeGB = sizeBytes / GiB;
  const overhead = overheadFor(ctxSize);
  const needGB = sizeGB * overhead;
  const usable = hw.usableGB;
  const round = (n) => Math.round(n * 10) / 10;
  if (needGB <= usable * 0.85) {
    return { verdict: "fits", reason: `needs ~${round(needGB)} GB, you have ~${usable} GB usable`, needGB: round(needGB) };
  }
  if (needGB <= usable) {
    return {
      verdict: "tight",
      reason: `needs ~${round(needGB)} GB, close to your ~${usable} GB usable ceiling${hw.platform === "darwin" ? " (Metal working-set cap)" : ""}`,
      needGB: round(needGB),
    };
  }
  return {
    verdict: "no",
    reason: `needs ~${round(needGB)} GB, over your ~${usable} GB usable${hw.platform === "darwin" ? " (Metal caps a process near " + usable + " GB)" : ""}`,
    needGB: round(needGB),
  };
}

export const FIT_LABELS = { fits: "Fits", tight: "Tight", no: "Won't fit", unknown: "Unknown" };
