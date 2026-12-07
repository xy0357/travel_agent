"use strict";

const readline = require("node:readline/promises");
const { stdin, stdout } = require("node:process");
const { openPersistentSession } = require("./rednote_session.cjs");

const LOGIN_URL = "https://www.xiaohongshu.com/explore";

function xiaohongshuCookies(cookies) {
  return cookies.filter((cookie) => {
    const domain = String(cookie.domain || "").replace(/^\./, "").toLowerCase();
    return domain === "xiaohongshu.com" || domain.endsWith(".xiaohongshu.com");
  });
}

async function confirmInTerminal(timeoutSeconds, ask = (rl) => rl.question(
  "请在 Edge 中登录并完成安全验证；确认页面已登录后输入 YES 并回到此终端：",
)) {
  const terminal = readline.createInterface({ input: stdin, output: stdout });
  let timeout;
  try {
    const answer = await Promise.race([
      ask(terminal),
      new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("LOGIN_CONFIRM_TIMEOUT")), timeoutSeconds * 1000);
      }),
    ]);
    return String(answer).trim().toUpperCase() === "YES";
  } finally {
    clearTimeout(timeout);
    terminal.close();
  }
}

async function runLogin({ chromium, cookieManager, edgePath, profileDir, timeoutSeconds, confirmLogin = confirmInTerminal }) {
  let session;
  try {
    const browserOptions = {
      headless: false,
      args: ["--no-proxy-server"],
      timeout: 20_000,
    };
    if (edgePath) browserOptions.executablePath = edgePath;
    else browserOptions.channel = "msedge";
    session = await openPersistentSession(chromium, profileDir, browserOptions);
    const { context, page } = session;
    if (cookieManager.loadCookies) await session.seedCookies(await cookieManager.loadCookies());
    await page.goto(LOGIN_URL, { waitUntil: "domcontentloaded", timeout: 60_000 });

    if (!await confirmLogin(timeoutSeconds)) {
      throw new Error("LOGIN_NOT_CONFIRMED");
    }
    const cookies = xiaohongshuCookies(await context.cookies(LOGIN_URL));
    if (cookies.length === 0) {
      throw new Error("NO_XIAOHONGSHU_COOKIES");
    }
    await cookieManager.saveCookies(cookies);
    return true;
  } finally {
    if (session) await session.close();
  }
}

async function main() {
  const playwrightModule = process.env.REDNOTE_PLAYWRIGHT_MODULE;
  const cookieManagerModule = process.env.REDNOTE_COOKIE_MANAGER_MODULE;
  const cookiePath = process.env.REDNOTE_COOKIE_PATH;
  const edgePath = process.env.REDNOTE_EDGE_PATH;
  const profileDir = process.env.REDNOTE_PROFILE_DIR;
  const timeoutSeconds = Number(process.env.REDNOTE_LOGIN_TIMEOUT || "300");
  if (!playwrightModule || !cookieManagerModule || !cookiePath || !profileDir || !Number.isInteger(timeoutSeconds) || timeoutSeconds < 30) {
    throw new Error("LOGIN_CONFIGURATION_INVALID");
  }
  if (!stdin.isTTY) throw new Error("LOGIN_TERMINAL_REQUIRED");

  const { chromium } = require(playwrightModule);
  const { CookieManager } = require(cookieManagerModule);
  await runLogin({
    chromium,
    cookieManager: new CookieManager(cookiePath),
    edgePath,
    profileDir,
    timeoutSeconds,
  });
  stdout.write("REDNOTE_LOGIN_SAVED\n");
}

if (require.main === module) {
  main().catch((error) => {
    const code = String(error?.message || "").match(/^[A-Z][A-Z0-9_]+$/)?.[0] || "REDNOTE_LOGIN_FAILED";
    if (code === "LOGIN_TERMINAL_REQUIRED") {
      process.stderr.write("LOGIN_TERMINAL_REQUIRED: 请使用可写的交互终端运行登录脚本；尚未打开浏览器或更新 Cookie。\n");
      process.exitCode = 1;
      return;
    }
    process.stderr.write(`${code}; Cookie 未更新。\n`);
    process.exitCode = 1;
  });
}

module.exports = { confirmInTerminal, runLogin, xiaohongshuCookies };
