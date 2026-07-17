// Server-side hardware detection. Unlike the browser "Can I Run It?" (which can't read RAM and
// has to guess the chip), we run on the actual machine, so RAM/cores/chip are exact. We only
// estimate one thing: how much of that memory a local model can actually claim (Metal's working-set
// cap on Apple Silicon, a headroom cut elsewhere).
import os from "node:os";
import { execFile } from "node:child_process";

const GiB = 2 ** 30;

// Fraction of total memory a model+runtime can realistically use before the OS pushes back.
// Apple Silicon is unified memory but Metal caps a single process's working set at ~70-75% of RAM
// (the "~26-27GB on a 36GB Mac" ceiling we hit in practice). Non-Apple keeps a flat headroom cut.
function usableFraction(platform) {
  return platform === "darwin" ? 0.72 : 0.75;
}

function chipName() {
  return new Promise((res) => {
    if (process.platform !== "darwin") return res(`${os.arch()} CPU, ${os.cpus()?.length || "?"} cores`);
    execFile("sysctl", ["-n", "machdep.cpu.brand_string"], (e, out) => res((out || "").trim() || "Apple Silicon"));
  });
}

// One snapshot of the machine, cached by the caller. gpu is best-effort ("Metal" on macOS, else null).
export async function detectHardware() {
  const totalGB = Math.round(os.totalmem() / GiB);
  const frac = usableFraction(process.platform);
  return {
    chip: await chipName(),
    platform: process.platform,
    arch: os.arch(),
    cores: os.cpus()?.length || null,
    ramGB: totalGB,
    usableGB: Math.round(totalGB * frac),
    usableFraction: frac,
    gpu: process.platform === "darwin" ? "Metal (unified memory)" : null,
  };
}
