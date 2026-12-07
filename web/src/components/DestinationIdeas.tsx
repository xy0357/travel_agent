import { useState } from "react";
import { ArrowUpRight, ChevronDown, ChevronUp, Columns2, MapPin, RefreshCw } from "lucide-react";
import { destinationIdeas, destinationPrompt, destinationThemes } from "../lib/destinations";
import type { DestinationIdea, DestinationTheme } from "../lib/destinations";
import { destinationPhotos } from "../lib/destinationPhotos";
import type { DestinationPhoto } from "../lib/destinationPhotos";
import { ImageCompareSlider, MagneticButton, MorphDialog, SpotlightCard, TiltCard } from "./motion";

function DestinationCover({ photo, city }: { photo: DestinationPhoto; city: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="destination-cover">
      {failed ? <span className="destination-photo-fallback"><MapPin size={24} aria-hidden="true" />风景图暂不可用</span> : <img src={photo.image320} srcSet={`${photo.image320} 320w, ${photo.image640} 640w`} sizes="(max-width: 600px) calc((100vw - 45px) / 2), (max-width: 1100px) calc((100vw - 72px) / 2), 280px" width={640} height={400} alt={`${city} · ${photo.place}`} loading="lazy" decoding="async" onError={() => setFailed(true)} />}
      <span className="destination-place">{photo.place}</span>
    </span>
  );
}

export function DestinationIdeas({ onSelect }: { onSelect: (prompt: string) => void }) {
  const [theme, setTheme] = useState<DestinationTheme | "全部">("全部");
  const [expanded, setExpanded] = useState(false);
  const [photoIndex, setPhotoIndex] = useState(() => Math.floor(Math.random() * 2));
  const [compareMode, setCompareMode] = useState(false);
  const [previewIdea, setPreviewIdea] = useState<DestinationIdea | null>(null);
  const [customDays, setCustomDays] = useState(3);
  const [customParty, setCustomParty] = useState("2人");
  const matches = destinationIdeas.filter((idea) => theme === "全部" || idea.theme === theme);
  const visible = expanded ? matches : matches.slice(0, 8);
  const openIdeaPreview = (idea: DestinationIdea) => {
    setPreviewIdea(idea);
    setCustomDays(idea.days);
    setCustomParty("2人");
  };
  const buildTailoredPrompt = (idea: DestinationIdea) => {
    const base = destinationPrompt(idea);
    if (customDays === idea.days && customParty === "2人") return base;
    return `${base}（期望行程调整为 ${customDays} 天，出行安排：${customParty}）`;
  };
  return (
    <section className="destination-ideas" aria-label="推荐地点集">
      <div className="destinations-heading">
        <div><h3>还有这些地方，值得出发</h3><p>按你喜欢的旅行方式，挑一个目的地。</p></div>
        <div className="destinations-actions">
          <span>{matches.length} 个地点</span>
          <button type="button" className="destinations-photos-refresh" onClick={() => setCompareMode((v) => !v)}>
            <Columns2 size={14} aria-hidden="true" />
            {compareMode ? "单图浏览" : "双景对比"}
          </button>
          <button type="button" className="destinations-photos-refresh" onClick={() => setPhotoIndex((value) => 1 - value)}><RefreshCw size={14} aria-hidden="true" />换组照片</button>
        </div>
      </div>
      <div className="destination-themes" role="group" aria-label="按旅行方式筛选">{(["全部", ...destinationThemes] as const).map((item) => <button key={item} type="button" aria-pressed={theme === item} onClick={() => { setTheme(item); setExpanded(false); }}>{item}</button>)}</div>
      <div className="destination-list">{visible.map((idea) => {
        const pair = destinationPhotos[idea.id];
        const photo = pair[photoIndex];
        return (
          <TiltCard key={idea.id} maxDeg={3.5}>
            <SpotlightCard>
              <div className="destination-option-shell">
                {compareMode && pair.length >= 2 && (
                  <div style={{ height: "148px" }}>
                    <ImageCompareSlider
                      beforeSrc={pair[0].image640}
                      afterSrc={pair[1].image640}
                      beforeLabel={pair[0].place}
                      afterLabel={pair[1].place}
                    />
                  </div>
                )}
                <button type="button" className="destination-option" data-destination={idea.id} aria-label={`${idea.name} · ${idea.highlights}，打开详情预览`} onClick={() => openIdeaPreview(idea)}>
                  {!compareMode && <DestinationCover key={photo.id} photo={photo} city={idea.name} />}
                  <span className="destination-copy">
                    <span className="destination-title"><strong>{idea.name}</strong><span className="destination-arrow"><ArrowUpRight size={16} aria-hidden="true" /></span></span>
                    <small>{idea.region} · {idea.days} 天灵感</small>
                    <span className="destination-highlights">{idea.highlights}</span>
                  </span>
                </button>
              </div>
            </SpotlightCard>
          </TiltCard>
        );
      })}</div>
      {matches.length > 8 && <button type="button" className="destinations-expand" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>{expanded ? "收起地点" : `查看全部 ${matches.length} 个地点`}{expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}</button>}
      <p className="destination-guidance" role="status">{theme === "全部" ? "国内目的地灵感" : theme} · 显示 {visible.length} / {matches.length} 个；点击卡片可先预览与微调天数再填入需求。</p>
      <p className="destination-photo-credit">风景为历史实拍，出发前请核验开放信息。<a href="/images/recommendations/credits.html" target="_blank" rel="noreferrer">查看摄影与授权</a></p>
      <MorphDialog
        open={Boolean(previewIdea)}
        ariaLabel={previewIdea ? `${previewIdea.name}灵感预览` : "目的地预览"}
        title={previewIdea ? `${previewIdea.name} · ${previewIdea.theme}` : ""}
        subtitle={previewIdea ? `${previewIdea.region} · ${previewIdea.highlights}` : ""}
        onClose={() => setPreviewIdea(null)}
      >
        {previewIdea && (() => {
          const pair = destinationPhotos[previewIdea.id as keyof typeof destinationPhotos] ?? [];
          const dayOptions = Array.from(new Set([Math.max(2, previewIdea.days - 1), previewIdea.days, previewIdea.days + 1]));
          return (
            <>
              {pair.length >= 2 && (
                <div className="morph-destination-compare">
                  <ImageCompareSlider
                    beforeSrc={pair[0].image640}
                    afterSrc={pair[1].image640}
                    beforeLabel={pair[0].place}
                    afterLabel={pair[1].place}
                  />
                </div>
              )}
              <div className="morph-destination-pills">
                <span>行程天数</span>
                {dayOptions.map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`morph-pill-btn ${customDays === d ? "is-active" : ""}`.trim()}
                    onClick={() => setCustomDays(d)}
                  >
                    {d} 天
                  </button>
                ))}
              </div>
              <div className="morph-destination-pills">
                <span>同行组合</span>
                {(["2人", "1人独行", "3-4人同行", "带长辈慢游"] as const).map((party) => (
                  <button
                    key={party}
                    type="button"
                    className={`morph-pill-btn ${customParty === party ? "is-active" : ""}`.trim()}
                    onClick={() => setCustomParty(party)}
                  >
                    {party}
                  </button>
                ))}
              </div>
              <div className="morph-dialog-footer">
                <small style={{ color: "#5b6578" }}>选中后仅填入输入框，方便继续补充出发地与日期</small>
                <MagneticButton
                  type="button"
                  className="morph-cta-btn"
                  maxShift={4}
                  onClick={() => {
                    onSelect(buildTailoredPrompt(previewIdea));
                    setPreviewIdea(null);
                  }}
                >
                  填入规划需求
                  <ArrowUpRight size={15} />
                </MagneticButton>
              </div>
            </>
          );
        })()}
      </MorphDialog>
    </section>
  );
}
