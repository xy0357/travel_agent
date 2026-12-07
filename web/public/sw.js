const CACHE_NAME = "travel-agent-shell-v3";
const SHELL_URLS = [
  "/",
  "/index.html",
  "/startup-check.js",
  "/favicon.svg",
  "/manifest.webmanifest",
];

function extractShellAssetUrls(html) {
  if (typeof html !== "string" || !html) return [];
  const found = new Set();
  const manifest = html.match(/<meta name="travel-build-assets" content="([^"]*)"/);
  for (const asset of (manifest?.[1] ?? "").split(" ")) {
    if (asset.startsWith("/assets/")) found.add(asset);
  }
  const attrPattern = /(?:src|href)=["']([^"'#?]+)["']/gi;
  let match;
  while ((match = attrPattern.exec(html)) !== null) {
    const raw = match[1];
    if (!raw || !raw.startsWith("/") || raw.startsWith("//")) continue;
    if (
      raw.startsWith("/assets/") ||
      raw.endsWith(".js") ||
      raw.endsWith(".css") ||
      raw.endsWith(".svg") ||
      raw.endsWith(".webmanifest")
    ) {
      found.add(raw);
    }
  }
  return Array.from(found);
}

async function cacheHtmlDependencies(cache, html) {
  const urls = extractShellAssetUrls(html);
  if (!urls.length) return;
  await Promise.allSettled(
    urls.map(async (url) => {
      const hit = await cache.match(url);
      if (!hit) {
        await cache.add(url).catch(() => undefined);
      }
    }),
  );
  if (!html.includes('name="travel-build-assets"')) return;
  const urlSet = new Set(urls);
  const existingKeys = await cache.keys();
  await Promise.allSettled(
    existingKeys
      .filter((req) => {
        try {
          const parsed = new URL(req.url);
          return (
            parsed.origin === self.location.origin &&
            parsed.pathname.startsWith("/assets/") &&
            !urlSet.has(parsed.pathname)
          );
        } catch {
          return false;
        }
      })
      .map((req) => cache.delete(req)),
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then(async (cache) => {
        await cache.addAll(SHELL_URLS);
        const indexResp = await cache.match("/index.html");
        if (indexResp && typeof indexResp.text === "function") {
          const html = await indexResp.text().catch(() => "");
          await cacheHtmlDependencies(cache, html);
        }
      })
      .catch(() => undefined)
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key !== CACHE_NAME)
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Never intercept or stale-cache backend API endpoints or SSE streams.
  if (url.pathname.startsWith("/api/")) return;

  if (req.mode === "navigate") {
    const lastSegment = url.pathname.split("/").pop() ?? "";
    const isSpaShellRoute =
      url.pathname === "/" ||
      url.pathname === "/index.html" ||
      !/\.[a-z0-9]+$/i.test(lastSegment);
    event.respondWith(
      fetch(req)
        .then((resp) => {
          const contentType = (resp?.headers?.get?.("content-type") || "").toLowerCase();
          if (isSpaShellRoute && resp && resp.ok && contentType.includes("text/html")) {
            const cloneA = resp.clone();
            const cloneB = resp.clone();
            const cloneForDeps = resp.clone();
            event.waitUntil(
              caches
                .open(CACHE_NAME)
                .then(async (cache) => {
                  await cache.put("/index.html", cloneA).catch(() => undefined);
                  await cache.put("/", cloneB).catch(() => undefined);
                  const html =
                    typeof cloneForDeps?.text === "function"
                      ? await cloneForDeps.text().catch(() => "")
                      : "";
                  await cacheHtmlDependencies(cache, html);
                })
                .catch(() => undefined),
            );
          }
          return resp;
        })
        .catch(async () => {
          const hit = await caches.match(req, { ignoreSearch: true });
          if (hit) return hit;
          if (!isSpaShellRoute) return Response.error();
          const fallback = (await caches.match("/index.html")) || (await caches.match("/"));
          return fallback || Response.error();
        }),
    );
    return;
  }

  // Static assets: stale-while-revalidate.
  const isStaticAsset =
    url.pathname.startsWith("/assets/") ||
    url.pathname.endsWith(".svg") ||
    url.pathname.endsWith(".js") ||
    url.pathname.endsWith(".css") ||
    url.pathname.endsWith(".png") ||
    url.pathname.endsWith(".jpg") ||
    url.pathname.endsWith(".webp") ||
    url.pathname.endsWith(".webmanifest");
  if (!isStaticAsset) return;

  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      // Build assets are immutable across request headers. A module request can
      // send Origin even when the service worker's precache request did not.
      const cached = await cache.match(req, { ignoreVary: url.pathname.startsWith("/assets/") });
      const networkUpdate = fetch(req)
        .then((resp) => {
          const contentType = (resp?.headers?.get?.("content-type") || "").toLowerCase();
          if (
            resp &&
            resp.status === 200 &&
            resp.type === "basic" &&
            !contentType.includes("text/html")
          ) {
            return cache
              .put(req, resp.clone())
              .catch(() => undefined)
              .then(() => resp);
          }
          return resp;
        })
        .catch(() => undefined);
      if (cached) {
        event.waitUntil(networkUpdate);
        return cached;
      }
      const fresh = await networkUpdate;
      return fresh || Response.error();
    }),
  );
});
