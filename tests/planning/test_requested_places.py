"""点名地点解析：带修饰语的非地点词不能被当成用户想去的景点。"""

from agent.planning.requests import requested_places


def test_transport_instruction_is_not_a_named_sight():
    # 真实失败样本：query 里写「安排必要接驳」，曾被解析成"用户明确想去必要接驳"，
    # 于是模型被迫把一句流程要求排成景点，整轮被 requested_place_missing 拖进 loop。
    query = (
        "2026年11月5日至11月6日，从北京去西安玩2天，2名成人。想去大雁塔和西安城墙，"
        "公共交通为主。为车站到景点、景点之间及返程到站安排必要接驳，列明每段来源和未核验项。"
    )
    assert requested_places(query) == ["大雁塔", "西安城墙"]


def test_modifier_wrapped_non_place_words_are_filtered():
    assert requested_places("想去西湖和孤山，安排必要接驳与交通细节") == ["西湖", "孤山"]


def test_real_sights_are_still_detected():
    assert requested_places("想去外滩和豫园，午餐在附近解决") == ["外滩", "豫园"]
