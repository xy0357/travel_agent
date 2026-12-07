export function safeMarkdownHref(raw?: string): string | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("//")) return undefined;
  if (trimmed.startsWith("#")) return trimmed;
  try {
    const parsed = new URL(trimmed);
    if (["http:", "https:", "mailto:"].includes(parsed.protocol)) {
      return trimmed;
    }
  } catch {
    /* Invalid or relative URL */
  }
  return undefined;
}

export function safeMarkdownImageSrc(raw?: string): string | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim();
  if (!trimmed || !trimmed.startsWith("/") || trimmed.startsWith("//") || trimmed.includes("\\")) {
    return undefined;
  }
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) {
    return undefined;
  }
  try {
    const parsed = new URL(trimmed, "https://same-origin.invalid");
    if (parsed.origin !== "https://same-origin.invalid") return undefined;
    const path = parsed.pathname;
    const isRednoteImage = /^\/api\/runs\/[a-zA-Z0-9_-]+\/rednote-images\/\d+$/.test(path);
    const isDestinationImage = path === "/api/destination-image";
    const isLocalImage = /^\/images\/[^?#\\]+$/.test(path) && !path.includes("..");
    if (!isRednoteImage && !isDestinationImage && !isLocalImage) {
      return undefined;
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}`;
  } catch {
    return undefined;
  }
}
