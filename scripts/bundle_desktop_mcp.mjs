import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { builtinModules } from "node:module";
import { pathToFileURL } from "node:url";
import { spawn, spawnSync } from "node:child_process";

const ROOT = path.resolve(import.meta.dirname, "..");
const internalDirArg = process.argv[2];
if (!internalDirArg) {
  console.error("Usage: node scripts/bundle_desktop_mcp.mjs <dist_internal_dir>");
  process.exit(1);
}
const internalDir = path.resolve(internalDirArg);
const rolldownEntry = path.join(ROOT, "web", "node_modules", "rolldown", "dist", "index.mjs");
if (!fs.existsSync(rolldownEntry)) {
  throw new Error(`Missing rolldown at ${rolldownEntry}. Run "npm --prefix web ci" first.`);
}

const { rolldown } = await import(pathToFileURL(rolldownEntry).href);
const NODE_BUILTINS = new Set(builtinModules.flatMap((mod) => [mod, `node:${mod}`]));

function assertBuiltinOnly(imports, label) {
  const nonBuiltin = (imports || []).filter((spec) => !NODE_BUILTINS.has(spec));
  if (nonBuiltin.length > 0) {
    throw new Error(`${label} bundle still has external non-builtin imports: ${nonBuiltin.join(", ")}`);
  }
}

function pruneNodeModulesKeepPackage(nodeModulesDir, keepPkgName, stagedRelFiles) {
  const entries = fs.readdirSync(nodeModulesDir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(nodeModulesDir, entry.name);
    if (entry.name !== keepPkgName) {
      fs.rmSync(full, { recursive: true, force: true });
    }
  }
  const pkgDir = path.join(nodeModulesDir, keepPkgName);
  const keepSet = new Set(stagedRelFiles.map((rel) => rel.replaceAll("\\", "/")));
  function cleanDir(dir, prefix = "") {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        const prefixDot = `${rel}/`;
        const hasKeptDescendant = [...keepSet].some((k) => k.startsWith(prefixDot));
        if (hasKeptDescendant) {
          cleanDir(full, rel);
        } else {
          fs.rmSync(full, { recursive: true, force: true });
        }
      } else if (!keepSet.has(rel)) {
        fs.rmSync(full, { force: true });
      }
    }
  }
  cleanDir(pkgDir);
}

async function bundleRail() {
  const mcpRoot = path.join(internalDir, ".mcp", "rail");
  const nodeModulesDir = path.join(mcpRoot, "node_modules");
  const pkgDir = path.join(nodeModulesDir, "12306-mcp");
  const entryPath = path.join(pkgDir, "build", "index.js");
  if (!fs.existsSync(entryPath)) {
    throw new Error(`Missing 12306-mcp entry: ${entryPath}`);
  }

  const pkgMeta = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ta-rail-bundle-"));
  try {
    fs.writeFileSync(
      path.join(tmpDir, "package.json"),
      JSON.stringify({ name: pkgMeta.name, version: pkgMeta.version, type: "module" }, null, 2) + "\n"
    );
    const tmpOut = path.join(tmpDir, "index.js");
    const bundle = await rolldown({ input: entryPath, platform: "node" });
    const result = await bundle.write({
      file: tmpOut,
      format: "esm",
      minify: true,
      codeSplitting: false,
    });
    await bundle.close();
    assertBuiltinOnly(result.output?.[0]?.imports, "12306-mcp");

    const syntaxCheck = spawnSync(process.execPath, ["--check", tmpOut], { encoding: "utf8" });
    if (syntaxCheck.status !== 0) {
      throw new Error(`12306-mcp bundled syntax check failed: ${syntaxCheck.stderr}`);
    }

    fs.copyFileSync(tmpOut, entryPath);
    fs.writeFileSync(
      path.join(pkgDir, "package.json"),
      JSON.stringify(
        {
          name: pkgMeta.name,
          version: pkgMeta.version,
          type: pkgMeta.type || "module",
          main: "build/index.js",
        },
        null,
        2
      ) + "\n"
    );

    const keep = ["package.json", "build/index.js"];
    if (fs.existsSync(path.join(pkgDir, "LICENSE"))) keep.push("LICENSE");
    pruneNodeModulesKeepPackage(nodeModulesDir, "12306-mcp", keep);

    const bytes = fs.statSync(entryPath).size;
    console.log(`[bundle_desktop_mcp] rail bundled -> ${(bytes / 1048576).toFixed(2)} MB (node_modules pruned)`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function smokeTestOsm(entryPath) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [entryPath], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, NODE_USE_ENV_PROXY: "0" },
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`osm-mcp-server smoke timeout. stderr=${stderr.slice(0, 300)}`));
    }, 10000);
    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
      if (stdout.includes("distanceWithHaversine")) {
        clearTimeout(timer);
        child.kill();
        resolve();
      }
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });
    child.on("error", (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on("exit", (code) => {
      if (!stdout.includes("distanceWithHaversine")) {
        clearTimeout(timer);
        reject(new Error(`osm-mcp-server exited (${code}) without tools/list. stderr=${stderr.slice(0, 300)}`));
      }
    });
    child.stdin.write(
      JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "build-smoke", version: "1.0" } },
      }) + "\n"
    );
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} }) + "\n");
  });
}

async function bundleOsm() {
  const mcpRoot = path.join(internalDir, ".mcp", "osm");
  const nodeModulesDir = path.join(mcpRoot, "node_modules");
  const pkgDir = path.join(nodeModulesDir, "osm-mcp-server");
  const entryPath = path.join(pkgDir, "index.js");
  if (!fs.existsSync(entryPath)) {
    throw new Error(`Missing osm-mcp-server entry: ${entryPath}`);
  }

  const pkgMeta = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ta-osm-bundle-"));
  try {
    const tmpOut = path.join(tmpDir, "index.js");
    const bundle = await rolldown({ input: entryPath, platform: "node" });
    const result = await bundle.write({
      file: tmpOut,
      format: "cjs",
      minify: true,
      codeSplitting: false,
    });
    await bundle.close();
    assertBuiltinOnly(result.output?.[0]?.imports, "osm-mcp-server");

    fs.copyFileSync(tmpOut, entryPath);
    fs.writeFileSync(
      path.join(pkgDir, "package.json"),
      JSON.stringify(
        {
          name: pkgMeta.name,
          version: pkgMeta.version,
          type: pkgMeta.type || "commonjs",
          main: "index.js",
        },
        null,
        2
      ) + "\n"
    );

    pruneNodeModulesKeepPackage(nodeModulesDir, "osm-mcp-server", ["package.json", "index.js"]);
    await smokeTestOsm(entryPath);

    const bytes = fs.statSync(entryPath).size;
    console.log(`[bundle_desktop_mcp] osm bundled -> ${(bytes / 1048576).toFixed(2)} MB (smoke verified)`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

await bundleRail();
await bundleOsm();
