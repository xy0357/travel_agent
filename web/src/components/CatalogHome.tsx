import { useState } from "react";
import type { ReactNode } from "react";
import { ArrowDown, ArrowRight, ChevronLeft, ChevronRight, Columns2, RotateCcw } from "lucide-react";
import { catalogCoverPhotos, catalogInspiration, sceneryCredit, sceneryImage, sceneryPrompt } from "../lib/scenery";
import type { SceneryPhoto } from "../lib/scenery";
import {
  DraggableGallery,
  HoverImagePreview,
  ImageCompareSlider,
  MagneticButton,
  MorphDialog,
  SpotlightCard,
  TiltCard,
  runViewTransition,
} from "./motion";

const startingPoints = [
  { label: "上海，周末走走", previewIndex: 1, prompt: "从南京出发去上海玩2天，2人，预算3000元，想去外滩和城市漫步。请帮我规划路线，查铁路交通与费用；日期还未确定，请先告诉我需要补充什么。" },
  { label: "带长辈，慢游杭州", previewIndex: 2, prompt: "从上海出发，带两位65岁的长辈去杭州玩3天，共3人，预算6000元。不爬山，每天步行不超过5公里，想沿西湖慢游。日期待定，请说明交通、景区预约和需要确认的信息。" },
  { label: "西安，四天文化之旅", previewIndex: 3, prompt: "从北京去西安玩4天，2人，预算8000元，想看兵马俑、历史建筑和本地美食。请查交通费用、小红书攻略和景区票务来源；日期待定，请不要编造远期天气或班次。" },
];

function CatalogPhoto({ photo, cover = false }: { photo: SceneryPhoto; cover?: boolean }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return <span className="catalog-photo-fallback" role={cover ? "img" : undefined} aria-label={cover ? `${photo.label}图片暂不可用` : undefined} aria-hidden={cover ? undefined : true}>图片暂不可用</span>;
  }
  return cover
    ? <img src={sceneryImage(photo, 1280)} alt={`${photo.label}景点实拍`} width="1280" height="800" fetchPriority="high" decoding="async" onError={() => setFailed(true)} />
    : <img src={sceneryImage(photo)} alt="" width="640" height="400" loading="lazy" decoding="async" onError={() => setFailed(true)} />;
}

export function CatalogHome({ photos, composer, onSelect, onRotate, changed }: {
  photos: SceneryPhoto[];
  composer: ReactNode;
  onSelect: (prompt: string) => void;
  onRotate: () => void;
  changed: boolean;
}) {
  const [page, setPage] = useState(0);
  const [compareCover, setCompareCover] = useState(false);
  const [previewStory, setPreviewStory] = useState<SceneryPhoto | null>(null);
  const [storyDays, setStoryDays] = useState(3);
  const pageCount = catalogCoverPhotos.length;
  const photo = catalogCoverPhotos[page];
  const nextPhoto = catalogCoverPhotos[(page + 1) % pageCount];
  const turnPage = (offset: number) =>
    runViewTransition(() => setPage(current => (current + offset + pageCount) % pageCount));

  return <section className="catalog-home" aria-label="开始规划行程">
    <div className="catalog-hero">
    <div className="catalog-introduction">
      <h1>把想去的地方，<br />变成一段好旅程。</h1>
      <p>从一个想法开始，安排路线、日程与预算。</p>
    </div>
    <section className="catalog-planning" aria-labelledby="catalog-planning-title">
      <h2 id="catalog-planning-title" className="sr-only">这次，想去哪儿？</h2>
      <div className="catalog-planning-form">{composer}</div>
      <div className="catalog-starting-points" aria-label="旅行需求示例">
        {startingPoints.map((point) => {
          const previewPhoto = catalogCoverPhotos[point.previewIndex % pageCount];
          return (
            <HoverImagePreview
              key={point.label}
              src={sceneryImage(previewPhoto, 640)}
              title={point.label}
              subtitle={previewPhoto.label}
            >
              <button type="button" onClick={() => onSelect(point.prompt)}>
                {point.label}
                <ArrowRight size={12} />
              </button>
            </HoverImagePreview>
          );
        })}
      </div>
    </section>
    <div className="catalog-cover" role="region" aria-label="旅行相册" onKeyDown={event => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      turnPage(event.key === "ArrowLeft" ? -1 : 1);
    }}>
      <div className="catalog-cover-stack">
        <div className="catalog-cover-back" aria-hidden="true">
          <CatalogPhoto key={nextPhoto.id} photo={nextPhoto} />
        </div>
        <figure className="catalog-cover-main">
          {compareCover ? (
            <ImageCompareSlider
              beforeSrc={sceneryImage(photo, 1280)}
              afterSrc={sceneryImage(nextPhoto, 1280)}
              beforeLabel={photo.label}
              afterLabel={nextPhoto.label}
            />
          ) : (
            <CatalogPhoto key={photo.id} photo={photo} cover />
          )}
        </figure>
      </div>
      <div className="catalog-photo-credits">
        <div className="catalog-photo-caption" aria-live="polite">
          <strong>{photo.label}</strong>
          <a href={sceneryCredit(photo)} target="_blank" rel="noopener noreferrer">摄影来源</a>
        </div>
        <div className="catalog-photo-controls">
          <button
            type="button"
            onClick={() => setCompareCover((v) => !v)}
            aria-label={compareCover ? "退出双景对比" : "双景对比模式"}
            title={compareCover ? "退出双景对比" : "双景滑块对比"}
            style={compareCover ? { borderColor: "#2458d3", background: "#eaf0ff" } : undefined}
          >
            <Columns2 size={16} />
          </button>
          <button type="button" onClick={() => turnPage(-1)} aria-label="上一张照片"><ChevronLeft size={18} /></button>
          <span aria-label={`第 ${page + 1} 张，共 ${pageCount} 张`}>{page + 1} / {pageCount}</span>
          <button type="button" onClick={() => turnPage(1)} aria-label="下一张照片"><ChevronRight size={18} /></button>
        </div>
      </div>
    </div>
    <a className="catalog-stories-link" href="#destination-stories">看看下一站<ArrowDown size={13} /></a>
    </div>
    <section id="destination-stories" className="catalog-stories" aria-labelledby="catalog-stories-title">
      <header className="catalog-section-heading"><div><h2 id="catalog-stories-title">下一站，从心动开始。</h2><p>山野、湖畔，或一座还没去过的城市。</p></div><button onClick={onRotate}><RotateCcw size={14} />换一组</button></header>
      <DraggableGallery ariaLabel="灵感目的地拖拽画廊">
        {catalogInspiration(photos).map((photo) => (
          <TiltCard key={photo.id} maxDeg={2.5}>
            <SpotlightCard>
              <button
                className="catalog-destination"
                onClick={() => {
                  setPreviewStory(photo);
                  setStoryDays(photo.days);
                }}
              >
                <CatalogPhoto photo={photo} />
                <span className="catalog-destination-copy"><strong>{photo.label}</strong><ArrowRight size={15} /><small>{photo.days} 天灵感 · {photo.detail}</small></span>
              </button>
            </SpotlightCard>
          </TiltCard>
        ))}
      </DraggableGallery>
      <MorphDialog
        open={Boolean(previewStory)}
        ariaLabel={previewStory ? `${previewStory.label} 灵感详情` : "景点灵感预览"}
        title={previewStory?.label}
        subtitle={previewStory?.detail}
        onClose={() => setPreviewStory(null)}
      >
        {previewStory && (
          <>
            <div className="morph-photo-lightbox">
              <img src={sceneryImage(previewStory, 1280)} alt={`${previewStory.label}风景`} />
            </div>
            <div className="morph-destination-pills">
              <span>建议游玩天数</span>
              {[2, 3, 4, 5].map((d) => (
                <button
                  key={d}
                  type="button"
                  className={`morph-pill-btn ${storyDays === d ? "is-active" : ""}`.trim()}
                  onClick={() => setStoryDays(d)}
                >
                  {d} 天
                </button>
              ))}
            </div>
            <div className="morph-dialog-footer">
              <a href={sceneryCredit(previewStory)} target="_blank" rel="noopener noreferrer" style={{ color: "#2458d3", fontSize: "0.8rem" }}>
                查看摄影来源 ↗
              </a>
              <MagneticButton
                type="button"
                className="morph-cta-btn"
                maxShift={4}
                onClick={() => {
                  const base = sceneryPrompt(previewStory);
                  onSelect(storyDays === previewStory.days ? base : `${base}（计划安排约 ${storyDays} 天）`);
                  setPreviewStory(null);
                }}
              >
                用这个灵感开始规划
                <ArrowRight size={15} />
              </MagneticButton>
            </div>
          </>
        )}
      </MorphDialog>
      <p className="catalog-footnote">选择目的地仅填入需求，不会自动发送。照片为历史实拍，出行信息仍需核验。<a href="/images/destinations/credits.html" target="_blank" rel="noopener noreferrer">摄影与授权</a></p>
      <span className="sr-only" role="status">{changed ? "已换一组景点灵感，输入的需求保持不变。" : ""}</span>
    </section>
    <footer className="catalog-footer"><span>旅程</span><p>路线、日程、预算与来源，放在同一段旅程里。</p></footer>
  </section>;
}
