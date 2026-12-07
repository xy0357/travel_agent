import manifest from "../data/destination-photos.json" with { type: "json" };
import { destinationIdeas } from "./destinations.ts";
import type { DestinationId } from "./destinations.ts";

export interface DestinationPhoto {
  id: string;
  destinationId: DestinationId;
  place: string;
  image320: string;
  image640: string;
}

function photosFor(destinationId: DestinationId): readonly [DestinationPhoto, DestinationPhoto] {
  const photos = manifest.photos
    .filter(photo => photo.destinationId === destinationId)
    .map(photo => ({ ...photo, destinationId }));
  if (photos.length !== 2) throw new Error(`Expected two photos for ${destinationId}`);
  return [photos[0], photos[1]];
}

export const destinationPhotos = destinationIdeas.reduce((photos, destination) => {
  photos[destination.id] = photosFor(destination.id);
  return photos;
}, {} as Record<DestinationId, readonly [DestinationPhoto, DestinationPhoto]>);
