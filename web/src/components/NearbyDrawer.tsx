import { BookmarkPlus, Compass, Loader2, MessageSquare, Plus, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type NearbyPoiCategory, type NearbyPoiItem } from "../lib/api";
import { formatDistanceMeters } from "../lib/mapGeometry";
import type { AddWishlistInput } from "../features/workbench/useWishlist";
import type { GeoPoint } from "../types";
import { SkeletonCard } from "./motion";

const CATEGORIES: { id: NearbyPoiCategory; label: string }[] = [
  { id: "food", label: "美食小吃" },
  { id: "cafe", label: "咖啡茶饮" },
  { id: "indoor", label: "避雨室内" },
  { id: "convenience", label: "便利药店" },
];

export interface NearbyDrawerProps {
  anchorTitle: string;
  anchorGeo?: GeoPoint;
  destination: string;
  dayIndex: number;
  isOffline?: boolean;
  onInsertAfter?: (poi: NearbyPoiItem, dayIndex: number, afterTitle: string) => void;
  onAddToWishlist?: (input: AddWishlistInput) => void;
  onAskRednote?: (prompt: string) => void;
  onClose: () => void;
}

export function NearbyDrawer({
  anchorTitle,
  anchorGeo,
  destination,
  dayIndex,
  isOffline = false,
  onInsertAfter,
  onAddToWishlist,
  onAskRednote,
  onClose,
}: NearbyDrawerProps) {
  const [category, setCategory] = useState<NearbyPoiCategory>("food");
  const [loading, setLoading] = useState(false);
  const [items, setItems] = useState<NearbyPoiItem[]>([]);
  const [sourceLabel, setSourceLabel] = useState("");
  const [note, setNote] = useState("");
  const [addedIds, setAddedIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setAddedIds({});
  }, [anchorTitle, anchorGeo?.latitude, anchorGeo?.longitude]);

  useEffect(() => {
    let cancelled = false;
    if (isOffline) {
      setLoading(false);
      setItems([]);
      setNote("当前处于离线状态，恢复网络后即可实时搜索周边 1km 场所。");
      return;
    }
    if (!anchorGeo) {
      setLoading(false);
      setItems([]);
      setNote("当前站点暂无经纬度坐标，可先补全地图坐标或直接问小红书。");
      return;
    }
    setLoading(true);
    setNote("");
    api
      .searchNearby({
        lat: anchorGeo.latitude,
        lng: anchorGeo.longitude,
        category,
        radius_m: 1000,
        city: destination,
        destination,
      })
      .then((res) => {
        if (cancelled) return;
        setItems(res.items ?? []);
        setSourceLabel(res.source === "amap" ? "高德周边" : res.source === "osm" ? "OSM 周边" : "");
        if (!res.ok) {
          setNote(res.degraded_note || "附近搜索暂不可用，可点击下方问小红书。");
        } else if ((res.items ?? []).length === 0) {
          setNote("1km 内未找到匹配场所，可切换分类或问小红书。");
        }
      })
      .catch(() => {
        if (!cancelled) {
          setItems([]);
          setNote("附近搜索请求失败，可稍后重试或问小红书。");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [anchorGeo?.latitude, anchorGeo?.longitude, category, destination, isOffline]);

  return (
    <section className="nearby-drawer" role="region" aria-label={`${anchorTitle} 附近 1km 搜索`}>
      <div className="nearby-drawer-head">
        <div>
          <strong>
            <Compass size={13} />
            {anchorTitle} 附近 1km
          </strong>
          {sourceLabel && <span className="nearby-source-badge">{sourceLabel}</span>}
        </div>
        <button
          type="button"
          className="nearby-close-btn"
          onClick={onClose}
          aria-label="关闭附近搜索"
        >
          <X size={14} />
        </button>
      </div>

      <div className="nearby-category-tabs" role="tablist" aria-label="周边分类">
        {CATEGORIES.map((cat) => (
          <button
            key={cat.id}
            type="button"
            role="tab"
            aria-selected={category === cat.id}
            className={category === cat.id ? "active" : ""}
            onClick={() => setCategory(cat.id)}
          >
            {cat.label}
          </button>
        ))}
      </div>

      {loading && (
        <div className="nearby-status" style={{ flexDirection: "column", alignItems: "stretch" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <Loader2 size={14} className="is-spinning" />
            <span>正在检索 1km 内场所…</span>
          </div>
          <SkeletonCard lines={2} />
          <SkeletonCard lines={2} />
        </div>
      )}

      {!loading && note && (
        <div className="nearby-note">
          <p>{note}</p>
          {onAskRednote && (
            <button
              type="button"
              className="nearby-rednote-btn"
              onClick={() =>
                onAskRednote(
                  `@小红书 ${destination} ${anchorTitle} 附近 1 公里有什么口碑${CATEGORIES.find((c) => c.id === category)?.label || "好店"}推荐 避坑`,
                )
              }
            >
              <MessageSquare size={12} />
              问小红书避坑
            </button>
          )}
        </div>
      )}

      {!loading && items.length > 0 && (
        <ul className="nearby-poi-list">
          {items.map((poi) => (
            <li key={poi.id} className="nearby-poi-row">
              <div className="nearby-poi-main">
                <div className="nearby-poi-title">
                  <strong>{poi.name}</strong>
                  <span className="nearby-distance-pill">{formatDistanceMeters(poi.distance_m)}</span>
                </div>
                <small>{poi.address || poi.type_label}</small>
              </div>
              <div className="nearby-poi-actions">
                {onInsertAfter && !isOffline && (
                  <button
                    type="button"
                    className="nearby-btn-primary"
                    onClick={() => {
                      onInsertAfter(poi, Math.max(0, dayIndex), anchorTitle);
                      setAddedIds((prev) => ({ ...prev, [poi.id]: true }));
                    }}
                  >
                    <Plus size={12} />
                    {addedIds[poi.id] ? "已请求插入" : "插入此站后"}
                  </button>
                )}
                {onAddToWishlist && (
                  <button
                    type="button"
                    className="nearby-btn"
                    onClick={() =>
                      onAddToWishlist({
                        name: poi.name,
                        category:
                          poi.category === "food" || poi.category === "cafe" ? "food" : "sight",
                        note: `${anchorTitle} 附近 ${formatDistanceMeters(poi.distance_m)} · ${poi.address}`,
                        source_persona: "高德地图",
                      })
                    }
                  >
                    <BookmarkPlus size={12} />
                    候选池
                  </button>
                )}
                {onAskRednote && !isOffline && (
                  <button
                    type="button"
                    className="nearby-btn"
                    onClick={() =>
                      onAskRednote(
                        `@小红书 ${destination} ${anchorTitle}附近「${poi.name}」值得去吗 有什么避坑建议`,
                      )
                    }
                  >
                    <MessageSquare size={12} />
                    问小红书
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
