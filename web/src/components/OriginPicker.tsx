import { MapPin } from "lucide-react";
import { chinaRegions, resolveOrigin } from "../lib/origin";
import type { OriginSelection } from "../lib/origin";

interface OriginPickerProps {
  value: OriginSelection | null;
  onChange: (value: OriginSelection | null) => void;
  disabled: boolean;
}

export function OriginPicker({ value, onChange, disabled }: OriginPickerProps) {
  const province = chinaRegions.find((region) => region.code === value?.provinceCode);
  const complete = resolveOrigin(value);
  return (
    <fieldset className="origin-picker" disabled={disabled} aria-describedby="origin-guidance">
      <legend><MapPin size={14} />从哪里出发</legend>
      <div className="origin-fields">
        <label><span>省份 / 地区</span><select aria-label="出发省份或地区" value={value?.provinceCode ?? ""} onChange={(event) => onChange(event.target.value ? { provinceCode: event.target.value, cityCode: "" } : null)}><option value="">暂不选择</option>{chinaRegions.map((region) => <option key={region.code} value={region.code}>{region.name}</option>)}</select></label>
        <label><span>城市 / 地区</span><select aria-label="出发城市或地区" value={value?.cityCode ?? ""} disabled={!province || disabled} onChange={(event) => { if (province) onChange({ provinceCode: province.code, cityCode: event.target.value }); }}><option value="">{province ? "请选择城市" : "先选择省份"}</option>{province?.cities.map((city) => <option key={city.code} value={city.code}>{city.name}</option>)}</select></label>
      </div>
      <p id="origin-guidance" role="status">{value && !complete ? "再选一个城市，就能带入出发地。" : complete ? "出发地已选好，发送时自动带入；文字中的出发地优先。" : "仅限国内地点；选好后无需在需求中重复填写。"}</p>
    </fieldset>
  );
}
