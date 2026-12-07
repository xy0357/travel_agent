"""Multi-companion travel preference mediation ("众口难调" 调解卡)."""

from __future__ import annotations

import re
from typing import Any

_SENIOR_RE = re.compile(r"老人|长辈|父母|爸妈|爷爷|奶奶|外公|外婆|带妈|带爸|银发|年纪大|腿脚")
_CHILD_RE = re.compile(r"孩子|小孩|儿童|宝宝|亲子|娃|小朋友|儿子|女儿|小学")
_COMPANION_NIGHT_RE = re.compile(r"夜市|夜宵|酒吧|夜游|打卡|网红|探店|拍照|逛街|购物|刺激|过山车|爬山|徒步")
_COMPANION_PERSONA_RE = re.compile(r"同伴|朋友|闺蜜|对象|男友|女友|老公|老婆|年轻人|同学|同事")

_LOW_WALK_RE = re.compile(r"少走路|少步行|不爬山|别太累|轻松|慢节奏|午休|休息|平缓")
_PARK_ZOO_RE = re.compile(r"乐园|迪士尼|环球|游乐场|动物园|海洋馆|水族馆|科技馆|博物馆")
_NIGHT_NEG_PREFIX_RE = re.compile(
    r"(?:不(?:要|用|需|想|打算|安排|去|逛|吃|喝|泡|玩|看|拍|买|爬|走)|"
    r"别(?:去|逛|吃|喝|泡|玩|看|拍|买|爬)|"
    r"不要|不用|无需|免去|取消|去掉|拒绝|避开|避免|禁止)\s*(?:[^，,。；;！？!\n]{0,6}?)$"
)
_BENIGN_ALLOW_PREFIX_RE = re.compile(r"(?:不要|别|不能|千万别)\s*错过\s*$")
_NIGHT_NEG_SUFFIX_RE = re.compile(
    r"^\s*(?:不去|不逛|不吃|不喝|不泡|不玩|不拍|不爬|不要|不用|无需|取消|免去|都不去|都不吃|都不逛)"
)
_NIGHT_DOUBLE_NEG_RE = re.compile(
    r"(?:不是|并非)\s*(?:不去|不想去|不要去|别去|不用|不需要|不)"
)


def _has_positive_night_or_active(text: str) -> bool:
    for clause in re.split(r"[，,。；;！？!?\n]+|(?=(?:但|但是|不过|而是))", text or ""):
        clause = _NIGHT_DOUBLE_NEG_RE.sub(" ", clause.strip()).strip()
        if not clause:
            continue
        for match in _COMPANION_NIGHT_RE.finditer(clause):
            before = clause[: match.start()]
            after = clause[match.end() :]
            if _NIGHT_NEG_SUFFIX_RE.match(after):
                continue
            if _NIGHT_NEG_PREFIX_RE.search(before) and not _BENIGN_ALLOW_PREFIX_RE.search(before):
                continue
            return True
    return False


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalize_member_entry(raw: dict[str, Any], index: int) -> dict[str, Any] | None:
    role = _clean_text(raw.get("role") or raw.get("name")) or f"成员{index + 1}"
    prefs = _clean_text(raw.get("preferences") or raw.get("preference") or raw.get("need"))
    raw_constraints = raw.get("constraints") or raw.get("hard_constraints") or []
    constraints = (
        [_clean_text(c) for c in raw_constraints if _clean_text(c)]
        if isinstance(raw_constraints, list)
        else [_clean_text(raw_constraints)]
        if _clean_text(raw_constraints)
        else []
    )
    if not prefs and not constraints:
        return None
    return {
        "role": role,
        "summary": prefs or "、".join(constraints),
        "hard_constraints": constraints,
        "_blob": f"{role} {prefs} {' '.join(constraints)}",
    }


def _extract_members_from_text(text: str) -> list[dict[str, Any]]:
    raw = _clean_text(text)
    if not raw:
        return []
    clauses = [part.strip() for part in re.split(r"[，,。；;\n]+", raw) if part.strip()]
    buckets: dict[str, list[str]] = {}
    order: list[str] = []

    def _add(role: str, snippet: str) -> None:
        if role not in buckets:
            buckets[role] = []
            order.append(role)
        clean = snippet.strip()
        if clean and clean not in buckets[role]:
            buckets[role].append(clean)

    for clause in clauses:
        matched_any = False
        if _SENIOR_RE.search(clause):
            _add("长辈/老人", clause)
            matched_any = True
        if _CHILD_RE.search(clause):
            _add("孩子/亲子", clause)
            matched_any = True
        if _COMPANION_PERSONA_RE.search(clause) or (
            not matched_any and _has_positive_night_or_active(clause)
        ):
            _add("同伴/年轻人", clause)

    if len(order) == 1 and (_LOW_WALK_RE.search(raw) or _PARK_ZOO_RE.search(raw)) and _has_positive_night_or_active(raw):
        _add("同伴/年轻人", next((c for c in clauses if _has_positive_night_or_active(c)), raw))

    result: list[dict[str, Any]] = []
    for role in order:
        snippets = buckets[role]
        constraints: list[str] = []
        joined = " ".join(snippets)
        if _LOW_WALK_RE.search(joined):
            constraints.append("控步数/平缓无陡坡")
        if "午休" in joined or "休息" in joined:
            constraints.append("留出午后休憩窗口")
        if _PARK_ZOO_RE.search(joined):
            constraints.append("包含亲子乐园/互动场馆")
        if _has_positive_night_or_active(joined):
            constraints.append("夜间美食/潮流打卡自由度")
        result.append({
            "role": role,
            "summary": "；".join(snippets)[:80],
            "hard_constraints": constraints,
            "_blob": f"{role} {joined}",
        })
    return result


def mediate_group_preferences(
    *,
    text: str = "",
    members: list[dict[str, Any]] | None = None,
    destination: str = "",
    days: int | None = None,
) -> dict[str, Any] | None:
    """Analyze multi-companion travel needs and emit a shared+split compromise plan."""
    parsed_members: list[dict[str, Any]] = []
    if isinstance(members, list):
        for idx, row in enumerate(members):
            if isinstance(row, dict):
                norm = _normalize_member_entry(row, idx)
                if norm is not None:
                    parsed_members.append(norm)
    if len(parsed_members) < 2 and text:
        parsed_members = _extract_members_from_text(text)
    if len(parsed_members) < 2:
        return None

    combined = " ".join(m["_blob"] for m in parsed_members)
    has_senior = any(_SENIOR_RE.search(m["_blob"]) or _LOW_WALK_RE.search(m["_blob"]) for m in parsed_members)
    has_child = any(_CHILD_RE.search(m["_blob"]) or _PARK_ZOO_RE.search(m["_blob"]) for m in parsed_members)
    has_night_or_active = any(_has_positive_night_or_active(m["_blob"]) for m in parsed_members)

    conflicts: list[str] = []
    if has_senior and has_child:
        conflicts.append("体力与节奏差异：长辈需平缓少走及午休，孩子倾向园区/互动项目时长较长")
    if has_senior and has_night_or_active:
        conflicts.append("作息与强度差异：长辈晚间宜早回休息，同伴希望保留夜市/夜宵或高强度打卡")
    if has_child and has_night_or_active and "夜" in combined:
        conflicts.append("晚间分流需求：亲子晚间不便熬夜逛夜市，同伴夜宵打卡宜单独分流")
    if not conflicts:
        conflicts.append("成员兴趣侧重点不同，全天绑定易造成部分成员疲劳或体验打折")

    dest_label = _clean_text(destination) or "目的地"
    day_prefix = f"{days}天" if isinstance(days, int) and days > 0 else ""

    shared_blocks = [
        {
            "slot": "09:00-11:50",
            "title": "全员同行段 · 核心平缓地标",
            "detail": (
                f"上午全体共同游览{dest_label}核心平缓景区（控步数、无陡坡），"
                "保留充足合影与休息长椅时间，节奏按体力最弱成员兜底。"
            ),
        },
        {
            "slot": "12:00-13:30",
            "title": "全员同行段 · 就近聚餐合桌",
            "detail": "选择景点附近或酒店/商圈口碑餐厅集中用餐，兼顾清淡热菜与本地招牌小吃。",
        },
    ]

    split_blocks: list[dict[str, Any]] = []
    if has_senior and (has_child or has_night_or_active):
        afternoon_groups: list[dict[str, str]] = [
            {
                "members": "长辈组",
                "plan": "回酒店午休或就近在景区茶馆/公园慢坐休憩 1.5~2 小时",
            }
        ]
        if has_child:
            afternoon_groups.append({
                "members": "亲子/活力组",
                "plan": "前往主题乐园、动物园/海洋馆或互动科普场馆集中体验",
            })
        elif has_night_or_active:
            afternoon_groups.append({
                "members": "同伴活力组",
                "plan": "自由逛拍街区、高阶徒步观景或小众咖啡店打卡",
            })
        split_blocks.append({
            "slot": "14:00-17:30",
            "title": "分头活动段 · 午后错峰体力分配",
            "groups": afternoon_groups,
            "rejoin_note": "18:00 在核心商圈或酒店大堂汇合晚餐",
        })

    if has_night_or_active:
        evening_groups = [
            {
                "members": "休息组（长辈/亲子）" if (has_senior and has_child) else "早休组",
                "plan": "晚餐后 20:00 前轻松回酒店洗漱休息，避免夜间奔波",
            },
            {
                "members": "夜游/夜宵组",
                "plan": "20:00 后结伴逛夜市、吃夜宵或拍摄城市夜景，自主打车返程",
            },
        ]
        split_blocks.append({
            "slot": "20:00-22:30",
            "title": "分头活动段 · 夜间自由打卡",
            "groups": evening_groups,
            "rejoin_note": "次日 09:00 酒店门口汇合继续全员上午行程",
        })

    if not split_blocks:
        split_blocks.append({
            "slot": "14:30-17:30",
            "title": "分头活动段 · 下午兴趣分流",
            "groups": [
                {"members": parsed_members[0]["role"], "plan": f"按偏好安排：{parsed_members[0]['summary']}"},
                {"members": parsed_members[1]["role"], "plan": f"按偏好安排：{parsed_members[1]['summary']}"},
            ],
            "rejoin_note": "18:00 统一回核心商圈餐厅汇合用晚餐",
        })

    member_out = [
        {"role": m["role"], "summary": m["summary"], "hard_constraints": m["hard_constraints"]}
        for m in parsed_members
    ]
    headline = f"已协调 {len(member_out)} 类同行诉求：全员共享核心段 + {len(split_blocks)} 个分头活动段"
    summary_lines = [f"{m['role']}（{m['summary']}）" for m in member_out]
    split_summary = "；".join(
        f"{blk['slot']} " + " / ".join(f"{g['members']}：{g['plan']}" for g in blk["groups"])
        for blk in split_blocks
    )
    planning_prompt = (
        f"@本地模型 请按以下「全员同行段 + 分头活动段」折中方案规划{dest_label}{day_prefix}行程：\n"
        f"- 同行成员诉求：{'；'.join(summary_lines)}\n"
        "- 全员同行段：每天上午安排平缓少步行的核心景点，中午全员就近合桌用餐；\n"
        f"- 分头活动段：{split_summary}，并保留夜间/午后休息组早回酒店与活力组汇合节点。"
    )

    items: list[dict[str, Any]] = [
        {
            "id": f"med-shared-{idx}",
            "title": f"[{blk['slot']}] {blk['title']}",
            "subtitle": blk["detail"],
            "meta": "全员同行段",
        }
        for idx, blk in enumerate(shared_blocks)
    ]
    for idx, blk in enumerate(split_blocks):
        group_desc = " ｜ ".join(f"{g['members']}：{g['plan']}" for g in blk["groups"])
        items.append({
            "id": f"med-split-{idx}",
            "title": f"[{blk['slot']}] {blk['title']}",
            "subtitle": group_desc,
            "meta": f"分头活动 · 汇合：{blk['rejoin_note']}",
        })

    mediation_data = {
        "headline": headline,
        "members": member_out,
        "conflicts": conflicts,
        "shared_blocks": shared_blocks,
        "split_blocks": split_blocks,
        "planning_prompt": planning_prompt,
    }
    tool_card = {
        "card_type": "mediation",
        "persona": "同行协调",
        "headline": headline,
        "total_count": len(items),
        "replyable": True,
        "items": items,
        "mediation": mediation_data,
    }
    return {**mediation_data, "tool_card": tool_card}
