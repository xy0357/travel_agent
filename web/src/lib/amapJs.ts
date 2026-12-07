export interface AMapOverlay {
  on(event: "click", listener: () => void): void;
}

export interface AMapInstance {
  add(overlays: AMapOverlay[]): void;
  remove(overlays: AMapOverlay[]): void;
  destroy(): void;
  getCenter(): { getLng(): number; getLat(): number };
  getZoom(): number;
  setZoomAndCenter(zoom: number, center: [number, number]): void;
  setCenter(center: [number, number]): void;
  setZoom(zoom: number): void;
  setFitView(overlays?: AMapOverlay[], immediately?: boolean, padding?: number[]): void;
  on(event: "moveend" | "zoomend" | "complete", listener: () => void): void;
  off(event: "moveend" | "zoomend" | "complete", listener: () => void): void;
  resize(): void;
}

export interface AMapSdk {
  Map: new (container: HTMLElement, options: Record<string, unknown>) => AMapInstance;
  Pixel: new (x: number, y: number) => unknown;
  Marker: new (options: Record<string, unknown>) => AMapOverlay;
  Polyline: new (options: Record<string, unknown>) => AMapOverlay;
}

declare global {
  interface Window {
    AMap?: AMapSdk;
    _AMapSecurityConfig?: { securityJsCode?: string };
  }
}

let sdkPromise: Promise<AMapSdk> | null = null;
let loadedKey: string | null = null;

export function loadAmapJs(apiKey: string, securityCode?: string | null): Promise<AMapSdk> {
  if (!apiKey) return Promise.reject(new Error("未配置高德 JS API Key"));
  if (sdkPromise && loadedKey === apiKey) return sdkPromise;
  if (window.AMap) return Promise.resolve(window.AMap);

  loadedKey = apiKey;
  sdkPromise = new Promise<AMapSdk>((resolve, reject) => {
    window._AMapSecurityConfig = securityCode ? { securityJsCode: securityCode } : {};
    const script = document.createElement("script");
    script.src = `https://webapi.amap.com/maps?v=2.0&key=${encodeURIComponent(apiKey)}`;
    script.async = true;
    script.onload = () => {
      if (window.AMap) {
        resolve(window.AMap);
      } else {
        script.remove();
        reject(new Error("高德 JS API 未提供地图对象"));
      }
    };
    script.onerror = () => {
      script.remove();
      reject(new Error("高德 JS API 加载失败"));
    };
    document.head.append(script);
  }).catch((error: unknown) => {
    sdkPromise = null;
    loadedKey = null;
    throw error;
  });
  return sdkPromise;
}
