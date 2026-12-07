"""Travel research uses pointpoint and dedicated facts, without generic webpages."""

import re


def _note_request_state(query: str) -> bool | None:
    verb = r"(?:搜索|搜一下|搜|查询|查找|查|读取|打开|读|参考|使用|用|看看|看一下|看|找)"
    note_url = r"https://(?:(?:www\.)?xiaohongshu\.com|xhslink\.com)/"
    opt_out = (
        r"(?:不需要|不用|不必|无需|禁止|停止|取消|别(?!人)|不想|不再|"
        r"不要(?!错过)|不(?=[使参考看用搜查听想再借要能](?!错过)))"
        r"(?:自动|主动|继续|想|先){0,2}\s*"
    )
    double_neg = re.compile(
        r"(?:不是|并非)\s*(?:不需要|不用|不必|无需|不想|不再|不看|不查|不搜|不去|不)"
    )
    request = re.compile(
        rf"{note_url}|"
        rf"{verb}.{{0,12}}(?:小红书|笔记)|"
        r"(?:小红书|笔记).{0,12}(?:搜索|正文|原文|链接|攻略|笔记|体验|参考|推荐|内容)"
    )
    negative = re.compile(
        rf"{opt_out}(?![^，,。；;\n！？!?]*?错过)[^，,。；;\n！？!?]*?(?:小红书|笔记|{note_url})|"
        r"(?:小红书|笔记)(?:的?(?:攻略|笔记|推荐|内容|搜索))?\s*"
        r"(?:不需要|不用了?|不必|无需|禁止|停止|取消|排除|别(?:看|用|搜|查|参考|推荐)|"
        r"不要(?:看|用|搜|查|参考|推荐|$|[，,。；;\n！？!?]))"
    )
    requested = None
    for clause in re.split(r"[，,。；;\n！？!?]|但是|不过|改为|还是请", query):
        cleaned = double_neg.sub(" ", clause)
        if negative.search(cleaned):
            requested = False
        elif request.search(cleaned):
            requested = True
    return requested


def _external_source_allowed(query: str, target_pattern: str) -> bool:
    opt_out = (
        r"(?:不需要|不用|不必|无需|禁止|停止|取消|别(?!人)|不想|不再|"
        r"不要(?!错过)|不(?=[使参考看用搜查听想再借要能问](?!错过)))"
        r"(?:再|自动|主动|继续|想|先){0,2}\s*"
    )
    double_neg = re.compile(
        r"(?:不是|并非)\s*(?:不需要|不用|不必|无需|不想|不再|不看|不查|不搜|不去|不)"
    )
    verb = r"(?:搜索|搜一下|搜|查询|查找|查|参考|使用|用|看看|看|听|问|借鉴|推荐)"
    negative = re.compile(
        rf"{opt_out}(?![^，,。；;\n！？!?]*?错过)[^，,。；;\n！？!?]*?(?:{target_pattern})|"
        rf"(?:{target_pattern})(?:的?(?:攻略|推荐|检索|搜索|建议))?\s*"
        r"(?:不需要|不用了?|不必|无需|禁止|停止|取消|排除|别(?:看|用|搜|查|参考|推荐|问)|"
        r"不要(?:看|用|搜|查|参考|推荐|问|$|[，,。；;\n！？!?]))"
    )
    positive = re.compile(rf"(?:{verb}|请|让|靠|可以|还是|继续|再)[^，,。；;\n！？!?]{{0,8}}(?:{target_pattern})")
    allowed = True
    for clause in re.split(r"[，,。；;\n！？!?]|但是|不过|改为|还是请", query or ""):
        had_double_neg = bool(double_neg.search(clause))
        cleaned = double_neg.sub(" ", clause)
        if negative.search(cleaned):
            allowed = False
        elif not allowed and (
            positive.search(cleaned)
            or (had_double_neg and re.search(target_pattern, cleaned))
        ):
            allowed = True
    return allowed


def explicit_note_request(query: str) -> bool:
    return _note_request_state(query) is True


def note_research_allowed(query: str) -> bool:
    return _note_request_state(query) is not False


def allowed_research_tool(name: str, query: str) -> bool:
    if name.startswith("rednote__"):
        return explicit_note_request(query)
    if name == "data__diandian_ask":
        return _external_source_allowed(query, r"点点")
    if name == "data__guide_search":
        return _external_source_allowed(query, r"(?:外部|公开)?攻略(?:搜索|检索)")
    return True
