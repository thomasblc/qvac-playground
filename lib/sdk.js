// SDK self-management: show the installed @qvac/sdk version vs npm latest, and install/update it
// from the UI. The recipe is a `test/` workspace member, so we ALWAYS install with --no-workspaces
// (a plain install churns the whole workspace). A running Node process keeps the old module in
// memory, so after a bump the server must RESTART - a browser reload is not enough.
import fs from "node:fs";
import path from "node:path";
import https from "node:https";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const RECIPE_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const PKG = "@qvac/sdk";

export function currentVersion() {
  try {
    const p = path.join(RECIPE_DIR, "node_modules", PKG, "package.json");
    return JSON.parse(fs.readFileSync(p, "utf8")).version || null;
  } catch { return null; }
}

// Query the public npm registry for dist-tags.latest. No deps; times out gracefully.
export function latestVersion() {
  return new Promise((resolve) => {
    const req = https.get(`https://registry.npmjs.org/${encodeURIComponent(PKG)}`, { timeout: 8000 }, (res) => {
      if (res.statusCode !== 200) { res.resume(); return resolve(null); }
      let data = ""; res.on("data", (c) => (data += c));
      res.on("end", () => { try { resolve(JSON.parse(data)["dist-tags"]?.latest || null); } catch { resolve(null); } });
    });
    req.on("timeout", () => { req.destroy(); resolve(null); });
    req.on("error", () => resolve(null));
  });
}

// The exact command we run, shown to the user before running (transparency + it teaches the one-liner).
export function updateCommand(version) {
  const target = version === "latest" || !version ? "latest" : String(version);
  return { cmd: "npm", args: ["install", `${PKG}@${target}`, "--no-workspaces"], display: `npm install ${PKG}@${target} --no-workspaces`, cwd: RECIPE_DIR };
}

// Only a fixed @qvac/sdk install is allowed (no free-text package field). Version must be "latest"
// or a plain semver - reject anything that could smuggle a second package / shell metachar.
export function validVersion(v) {
  if (v === undefined || v === null || v === "latest") return true;
  return /^\d+\.\d+\.\d+([-.][0-9A-Za-z.-]+)?$/.test(String(v));
}

// Run the install, streaming each output line to onLine. Resolves { ok, code }.
export function runUpdate(version, onLine) {
  return new Promise((resolve) => {
    if (!validVersion(version)) { onLine?.("refused: invalid version"); return resolve({ ok: false, code: -1 }); }
    const { cmd, args, cwd, display } = updateCommand(version);
    onLine?.("$ " + display);
    const child = spawn(cmd, args, { cwd, env: process.env });
    const pump = (buf) => String(buf).split(/\r?\n/).forEach((l) => l && onLine?.(l));
    child.stdout.on("data", pump);
    child.stderr.on("data", pump);
    child.on("error", (e) => { onLine?.("error: " + e.message); resolve({ ok: false, code: -1 }); });
    child.on("close", (code) => { onLine?.(`npm exited with code ${code}`); resolve({ ok: code === 0, code }); });
  });
}

// Restart the server so the freshly-installed module is loaded. Spawn a detached replacement that
// inherits our args, then exit. The child retries the listen briefly to ride out the port handover
// (see QVAC_RESTART_WAIT handling in server.js).
export function restartSelf() {
  const child = spawn(process.execPath, process.argv.slice(1), {
    cwd: process.cwd(),
    env: { ...process.env, QVAC_RESTART_WAIT: "1" },
    detached: true,
    stdio: "ignore",
  });
  child.unref();
  setTimeout(() => process.exit(0), 250);
}
