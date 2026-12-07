import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { safeMarkdownHref } from "./safeHref.ts";

describe("safeMarkdownHref", () => {
  it("allows https, http, mailto and hash anchors while rejecting relative and dangerous schemes", () => {
    assert.equal(safeMarkdownHref("https://example.com/path"), "https://example.com/path");
    assert.equal(safeMarkdownHref("http://example.com"), "http://example.com");
    assert.equal(safeMarkdownHref("mailto:test@example.com"), "mailto:test@example.com");
    assert.equal(safeMarkdownHref("#section-1"), "#section-1");

    assert.equal(safeMarkdownHref("//evil.example/steal"), undefined);
    assert.equal(safeMarkdownHref("/api/settings"), undefined);
    assert.equal(safeMarkdownHref("relative/path.html"), undefined);
    assert.equal(safeMarkdownHref("javascript:alert(1)"), undefined);
    assert.equal(safeMarkdownHref("data:text/html,<script>1</script>"), undefined);
  });
});
