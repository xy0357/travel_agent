import assert from "node:assert/strict";
import test from "node:test";
import { existsSync } from "node:fs";
import { destinationIdeas } from "./destinations.ts";
import { destinationPhotos } from "./destinationPhotos.ts";
import { catalogCoverPhotos, catalogInspiration, sceneryImage, sceneryPhotos } from "./scenery.ts";

const assetExists = path => existsSync(new URL(`../../public${path}`, import.meta.url));

test("catalog album starts at Five Flower Lake and contains distinct traceable landscapes", () => {
  assert.deepEqual(catalogCoverPhotos.map(photo => photo.id), ["five-flower-lake", "tianzi-mountain", "erhai-shore"]);
  assert.equal(new Set(catalogCoverPhotos.map(photo => photo.city)).size, 3);
  assert.ok(catalogCoverPhotos.every(photo => photo.source && photo.author && photo.license));
});

test("rotating inspiration remains distinct from the curated cover", () => {
  const input = [catalogCoverPhotos[0], ...sceneryPhotos.filter(photo => !photo.id.startsWith("west-lake")).slice(0, 4)];
  const before = input.map(photo => photo.id);
  const choices = catalogInspiration(input);
  assert.equal(choices.length, 3);
  assert.ok(choices.every(photo => !catalogCoverPhotos.includes(photo)));
  assert.deepEqual(input.map(photo => photo.id), before);
});

test("every destination retains two credited responsive photos from the manifest", () => {
  assert.deepEqual(Object.keys(destinationPhotos), destinationIdeas.map(destination => destination.id));
  for (const destination of destinationIdeas) {
    const photos = destinationPhotos[destination.id];
    assert.equal(photos.length, 2);
    assert.equal(new Set(photos.map(photo => photo.id)).size, 2);
    for (const photo of photos) {
      assert.equal(photo.destinationId, destination.id);
      assert.ok(photo.author && photo.license && photo.source);
      assert.ok(assetExists(photo.image320), photo.image320);
      assert.ok(assetExists(photo.image640), photo.image640);
    }
  }
});

test("all inspiration and cover image variants resolve after asset cleanup", () => {
  for (const photo of sceneryPhotos) assert.ok(assetExists(sceneryImage(photo)), photo.id);
  for (const photo of catalogCoverPhotos) {
    assert.equal(photo.wide, true);
    assert.ok(assetExists(sceneryImage(photo, 1280)), photo.id);
  }
});
