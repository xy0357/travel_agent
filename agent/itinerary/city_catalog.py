"""Domestic city POI catalog and city-agnostic sight, constraint, and food classifiers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from agent.maps.places import place_matches


@dataclass(frozen=True, slots=True)
class CityProfile:
    """Static POI, accessibility, culinary, and lodging metadata for one domestic city."""

    city: str
    fallback_pois: tuple[str, ...]
    free_open_terms: tuple[str, ...] = ()
    climbing_terms: tuple[str, ...] = ()
    island_long_walk_terms: tuple[str, ...] = ()
    morning_critical_terms: tuple[str, ...] = ()
    food_clues: tuple[str, ...] = ()
    default_lodging_area: str = ""
    default_lodging_poi: str = ""
    fallback_lodging_pois: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()


CITY_PROFILES: dict[str, CityProfile] = {
    "苏州": CityProfile(
        city="苏州",
        fallback_pois=("拙政园", "平江路", "双塔市集", "七里山塘", "十全街", "狮子林", "留园", "耦园"),
        free_open_terms=("平江路", "双塔市集", "七里山塘", "十全街", "观前街", "金鸡湖"),
        climbing_terms=("天平山", "灵岩山"),
        food_clues=(
            "哑巴生煎", "苏式焖肉面", "苏式爆鱼面", "苏式三虾面", "苏式汤面", "苏式本帮面", "苏式面",
            "焖肉面", "爆鱼面", "三虾面", "大肉面", "蟹黄面", "苏式小吃", "苏帮菜", "双塔市集小吃",
            "生煎包", "生煎", "汤包", "桂花糕", "糖粥", "海棠糕", "梅花糕", "评弹茶馆",
        ),
        default_lodging_area="观前街/平江路周边",
        default_lodging_poi="苏州南园宾馆",
        fallback_lodging_pois=("苏州吴宫泛太平洋酒店",),
    ),
    "杭州": CityProfile(
        city="杭州",
        fallback_pois=("西湖", "孤山", "断桥", "河坊街", "南宋御街", "小河直街", "大兜路", "中国丝绸博物馆", "胡雪岩故居"),
        free_open_terms=("西湖", "孤山", "断桥", "河坊街", "南宋御街", "小河直街", "大兜路", "花港观鱼", "柳浪闻莺", "曲院风荷"),
        climbing_terms=("宝石山", "北高峰", "玉皇山", "飞来峰", "灵隐飞来峰", "九溪", "龙井", "吴山", "城隍阁", "南高峰", "雷峰塔"),
        island_long_walk_terms=(
            "三潭印月", "小瀛洲", "苏堤", "白堤",
            "净慈寺", "敕建净慈禅寺", "花港观鱼",
            "太子湾", "太子湾公园", "杨公堤", "西溪湿地",
        ),
        food_clues=("片儿川", "西湖醋鱼", "龙井虾仁", "东坡肉", "葱包烩", "定胜糕", "杭帮菜", "拌川"),
        default_lodging_area="西湖凤起路地铁周边",
        default_lodging_poi="杭州西湖国宾馆",
        fallback_lodging_pois=("杭州君悦酒店",),
        aliases=(("茶叶博物馆", "中国茶叶博物馆"), ("丝绸博物馆", "中国丝绸博物馆")),
    ),
    "成都": CityProfile(
        city="成都",
        fallback_pois=("熊猫基地", "人民公园", "武侯祠", "锦里", "杜甫草堂", "文殊院", "春熙路", "青羊宫", "宽窄巷子"),
        free_open_terms=("人民公园", "宽窄巷子", "锦里", "春熙路", "太古里"),
        climbing_terms=("青城山", "峨眉山"),
        morning_critical_terms=("熊猫基地", "成都大熊猫繁育研究基地"),
        food_clues=("担担面", "钟水饺", "龙抄手", "甜水面", "三大炮", "钵钵鸡", "串串香", "川菜", "盖碗茶", "蛋烘糕", "冰粉", "冒菜"),
        default_lodging_area="春熙路地铁周边",
        default_lodging_poi="成都明宇尚雅饭店",
        fallback_lodging_pois=("成都香格里拉大酒店",),
    ),
    "上海": CityProfile(
        city="上海",
        fallback_pois=("外滩", "豫园", "城隍庙", "南京路步行街", "陆家嘴", "武康路", "新天地", "田子坊", "上海博物馆"),
        free_open_terms=("外滩", "南京路步行街", "南京东路", "陆家嘴", "武康路", "新天地", "田子坊", "城隍庙"),
        food_clues=("本帮菜", "南翔小笼", "小笼包", "葱油拌面", "排骨年糕", "鲜肉月饼", "蟹粉小笼", "腌笃鲜"),
        default_lodging_area="南京东路/人民广场周边",
        default_lodging_poi="上海外滩华尔道夫酒店",
        fallback_lodging_pois=("上海和平饭店",),
    ),
    "北京": CityProfile(
        city="北京",
        fallback_pois=("天坛公园", "北海公园", "什刹海", "前门大街", "南锣鼓巷", "故宫博物院", "颐和园", "雍和宫", "中国国家博物馆"),
        free_open_terms=("前门大街", "南锣鼓巷", "什刹海", "王府井步行街", "三里屯", "五道营胡同"),
        climbing_terms=("八达岭长城", "慕田峪长城", "居庸关长城", "金山岭长城", "司马台长城", "香山公园", "百望山", "景山公园"),
        morning_critical_terms=("故宫博物院", "故宫", "天安门广场", "中国国家博物馆", "八达岭长城"),
        food_clues=("北京烤鸭", "烤鸭", "炸酱面", "铜锅涮肉", "卤煮", "豆汁", "驴打滚", "门钉肉饼"),
        default_lodging_area="前门/王府井地铁周边",
        default_lodging_poi="北京东方君悦大酒店",
        fallback_lodging_pois=("北京王府井希尔顿酒店",),
    ),
    "西安": CityProfile(
        city="西安",
        fallback_pois=("西安城墙", "大雁塔", "回民街", "大唐不夜城", "西安钟楼", "小雁塔", "陕西历史博物馆", "大唐芙蓉园", "西安碑林博物馆"),
        free_open_terms=("回民街", "大唐不夜城", "永兴坊", "洒金桥"),
        climbing_terms=("华山", "翠华山", "骊山"),
        morning_critical_terms=("兵马俑", "秦始皇兵马俑博物馆", "陕西历史博物馆"),
        food_clues=("羊肉泡馍", "肉夹馍", "凉皮", "油泼面", "葫芦鸡", "biangbiang面", "甑糕", "胡辣汤"),
        default_lodging_area="钟楼/大雁塔地铁周边",
        default_lodging_poi="西安永宁门大景城堡酒店",
        fallback_lodging_pois=("西安香格里拉大酒店",),
    ),
    "南京": CityProfile(
        city="南京",
        fallback_pois=("夫子庙", "老门东", "玄武湖公园", "总统府", "南京博物院", "明孝陵", "鸡鸣寺", "侵华日军南京大屠杀遇难同胞纪念馆"),
        free_open_terms=("夫子庙", "老门东", "玄武湖", "玄武湖公园", "秦淮河", "颐和路"),
        climbing_terms=("紫金山", "栖霞山", "牛首山", "幕府山"),
        morning_critical_terms=("南京博物院", "中山陵"),
        food_clues=("盐水鸭", "鸭血粉丝汤", "锅贴", "美龄粥", "皮肚面", "烤鸭包", "糖芋苗"),
        default_lodging_area="新街口/夫子庙地铁周边",
        default_lodging_poi="金陵饭店",
        fallback_lodging_pois=("南京香格里拉大酒店",),
    ),
    "重庆": CityProfile(
        city="重庆",
        fallback_pois=("解放碑", "洪崖洞", "十八梯", "磁器口古镇", "鹅岭二厂文创公园", "弹子石老街", "罗汉寺", "重庆中国三峡博物馆", "湖广会馆"),
        free_open_terms=("解放碑", "洪崖洞", "十八梯", "磁器口古镇", "弹子石老街", "观音桥"),
        climbing_terms=("南山", "南山一棵树", "山城步道", "金佛山", "仙女山", "歌乐山", "缙云山"),
        food_clues=("重庆火锅", "重庆小面", "酸辣粉", "毛血旺", "江湖菜", "冰汤圆", "陈麻花", "熨斗糕"),
        default_lodging_area="解放碑/较场口地铁周边",
        default_lodging_poi="重庆国贸格兰维大酒店",
        fallback_lodging_pois=("重庆解放碑威斯汀酒店",),
    ),
    "广州": CityProfile(
        city="广州",
        fallback_pois=("沙面", "永庆坊", "陈家祠", "北京路步行街", "广州塔", "越秀公园", "广东省博物馆", "大佛寺", "圣心大教堂"),
        free_open_terms=("沙面", "永庆坊", "北京路步行街", "上下九步行街", "花城广场", "东山口"),
        climbing_terms=("白云山", "帽峰山"),
        food_clues=("早茶", "肠粉", "烧腊", "云吞面", "双皮奶", "煲仔饭", "白切鸡", "艇仔粥", "牛杂"),
        default_lodging_area="北京路/公园前地铁周边",
        default_lodging_poi="白天鹅宾馆",
        fallback_lodging_pois=("广州富力丽思卡尔顿酒店",),
    ),
    "深圳": CityProfile(
        city="深圳",
        fallback_pois=("深圳湾公园", "莲花山公园", "海上世界", "大梅沙海滨公园", "南头古城", "华侨城创意文化园", "锦绣中华民俗村", "世界之窗", "深圳博物馆"),
        free_open_terms=("深圳湾公园", "海上世界", "大梅沙海滨公园", "南头古城", "东门老街", "华侨城创意文化园"),
        climbing_terms=("梧桐山", "七娘山", "塘朗山", "大南山", "凤凰山"),
        food_clues=("早茶", "椰子鸡", "光明乳鸽", "沙井生蚝", "牛肉火锅", "肠粉", "猪肚鸡"),
        default_lodging_area="福田中心区/罗湖地铁周边",
        default_lodging_poi="深圳福田香格里拉大酒店",
        fallback_lodging_pois=("深圳香格里拉大酒店",),
    ),
    "厦门": CityProfile(
        city="厦门",
        fallback_pois=("中山路步行街", "沙坡尾", "南普陀寺", "厦门大学", "曾厝垵", "环岛路", "集美学村", "厦门园林植物园", "鼓浪屿"),
        free_open_terms=("中山路步行街", "沙坡尾", "曾厝垵", "环岛路", "八市"),
        climbing_terms=("日光岩", "云顶岩", "仙岳山", "狐尾山"),
        island_long_walk_terms=("鼓浪屿",),
        morning_critical_terms=("鼓浪屿", "厦门大学"),
        food_clues=("沙茶面", "土笋冻", "海蛎煎", "花生汤", "面线糊", "姜母鸭", "烧肉粽"),
        default_lodging_area="中山路/镇海路地铁周边",
        default_lodging_poi="厦门瑞颐大酒店",
        fallback_lodging_pois=("厦门康莱德酒店",),
    ),
    "青岛": CityProfile(
        city="青岛",
        fallback_pois=("栈桥", "八大关", "五四广场", "奥帆中心", "小青岛公园", "小麦岛公园", "台东步行街", "青岛啤酒博物馆", "大学路"),
        free_open_terms=("栈桥", "八大关", "五四广场", "奥帆中心", "小麦岛公园", "台东步行街", "大学路"),
        climbing_terms=("崂山", "信号山公园", "小鱼山", "浮山"),
        food_clues=("鲅鱼水饺", "青岛海鲜", "辣炒蛤蜊", "海肠捞饭", "海鲜焖子", "野馄饨", "脂渣"),
        default_lodging_area="五四广场/栈桥地铁周边",
        default_lodging_poi="青岛海景花园大酒店",
        fallback_lodging_pois=("青岛香格里拉大酒店",),
    ),
    "武汉": CityProfile(
        city="武汉",
        fallback_pois=("黄鹤楼", "江汉路步行街", "黎黄陂路", "昙华林", "汉口江滩", "武汉东湖", "湖北省博物馆", "古德寺", "晴川阁"),
        free_open_terms=("江汉路步行街", "黎黄陂路", "昙华林", "汉口江滩", "武汉东湖", "户部巷", "粮道街"),
        climbing_terms=("磨山", "木兰山", "龟山"),
        island_long_walk_terms=("东湖绿道",),
        morning_critical_terms=("湖北省博物馆",),
        food_clues=("热干面", "三鲜豆皮", "莲藕排骨汤", "面窝", "糊汤粉", "武昌鱼", "汤包"),
        default_lodging_area="江汉路/楚河汉街地铁周边",
        default_lodging_poi="武汉亚洲大酒店",
        fallback_lodging_pois=("武汉香格里拉大酒店",),
    ),
    "长沙": CityProfile(
        city="长沙",
        fallback_pois=("五一广场", "太平老街", "坡子街", "潮宗街", "湖南博物院", "天心阁", "杜甫江阁", "谢子龙影像艺术馆", "橘子洲"),
        free_open_terms=("五一广场", "太平老街", "坡子街", "潮宗街", "黄兴南路步行街"),
        climbing_terms=("岳麓山", "黑麋峰", "大围山"),
        morning_critical_terms=("湖南博物院",),
        food_clues=("臭豆腐", "糖油粑粑", "口味虾", "长沙米粉", "小龙虾", "剁椒鱼头", "湘菜"),
        default_lodging_area="五一广场/芙蓉广场地铁周边",
        default_lodging_poi="长沙君悦酒店",
        fallback_lodging_pois=("长沙尼依格罗酒店",),
    ),
    "昆明": CityProfile(
        city="昆明",
        fallback_pois=("翠湖公园", "昆明老街", "云南陆军讲武堂旧址", "滇池海埂公园", "斗南花市", "官渡古镇", "云南省博物馆", "南屏步行街"),
        free_open_terms=("翠湖公园", "昆明老街", "滇池海埂公园", "斗南花市", "官渡古镇", "南屏步行街"),
        climbing_terms=("西山龙门", "昆明西山", "轿子雪山"),
        food_clues=("过桥米线", "小锅米线", "汽锅鸡", "豆花米线", "鲜花饼", "菌子火锅", "烤豆腐"),
        default_lodging_area="翠湖/南屏街地铁周边",
        default_lodging_poi="昆明君乐酒店",
        fallback_lodging_pois=("昆明索菲特大酒店",),
    ),
    "大理": CityProfile(
        city="大理",
        fallback_pois=("大理古城", "崇圣寺三塔", "喜洲古镇", "双廊古镇", "才村码头", "龙龛码头", "理想邦"),
        free_open_terms=("大理古城", "喜洲古镇", "双廊古镇", "才村码头", "龙龛码头"),
        climbing_terms=("苍山", "洗马潭索道", "鸡足山"),
        island_long_walk_terms=("洱海环湖", "洱海生态廊道"),
        food_clues=("烤乳扇", "饵块", "砂锅鱼", "白族土八碗", "酸辣鱼", "破酥粑粑"),
        default_lodging_area="大理古城南门周边",
        default_lodging_poi="大理实力希尔顿酒店",
        fallback_lodging_pois=("大理国际大酒店",),
    ),
    "丽江": CityProfile(
        city="丽江",
        fallback_pois=("丽江古城", "束河古镇", "白沙古镇", "黑龙潭公园", "木府", "忠义市场"),
        free_open_terms=("丽江古城", "束河古镇", "白沙古镇", "黑龙潭公园", "忠义市场"),
        climbing_terms=("玉龙雪山", "云杉坪", "牦牛坪", "虎跳峡"),
        morning_critical_terms=("玉龙雪山",),
        food_clues=("腊排骨火锅", "黑山羊火锅", "鸡豆凉粉", "纳西烤鱼", "丽江粑粑", "米灌肠"),
        default_lodging_area="丽江古城口/忠义市场周边",
        default_lodging_poi="丽江和府洲际度假酒店",
        fallback_lodging_pois=("丽江古城英迪格酒店",),
    ),
    "桂林": CityProfile(
        city="桂林",
        fallback_pois=("象鼻山", "两江四湖", "东西巷", "逍遥楼", "靖江王府", "正阳步行街", "遇龙河", "阳朔西街"),
        free_open_terms=("两江四湖", "东西巷", "正阳步行街", "阳朔西街"),
        climbing_terms=("漓江相公山", "龙脊梯田", "独秀峰", "叠彩山", "伏波山"),
        food_clues=("桂林米粉", "啤酒鱼", "荔浦芋扣肉", "油茶", "田螺酿", "马蹄糕"),
        default_lodging_area="十字街/两江四湖周边",
        default_lodging_poi="桂林喜来登饭店",
        fallback_lodging_pois=("桂林宾馆",),
    ),
    "洛阳": CityProfile(
        city="洛阳",
        fallback_pois=("洛邑古城", "龙门石窟", "应天门", "白马寺", "洛阳博物馆", "丽景门", "天堂明堂", "关林"),
        free_open_terms=("洛邑古城", "丽景门", "十字街夜市", "十字街"),
        climbing_terms=("老君山", "洛阳白云山", "龙潭大峡谷"),
        morning_critical_terms=("龙门石窟",),
        food_clues=("洛阳水席", "牛肉汤", "羊肉汤", "不翻汤", "胡辣汤", "浆面条", "牡丹饼"),
        default_lodging_area="应天门/洛邑古城地铁周边",
        default_lodging_poi="洛阳牡丹大酒店",
        fallback_lodging_pois=("洛阳华阳广场国际大饭店",),
    ),
    "扬州": CityProfile(
        city="扬州",
        fallback_pois=("瘦西湖", "东关街", "个园", "何园", "大明寺", "皮市街", "中国大运河博物馆", "彩衣街"),
        free_open_terms=("东关街", "皮市街", "彩衣街"),
        climbing_terms=("蜀冈",),
        morning_critical_terms=("中国大运河博物馆",),
        food_clues=("扬州早茶", "蟹黄汤包", "烫干丝", "大煮干丝", "狮子头", "扬州炒饭", "三丁包", "阳春面"),
        default_lodging_area="文昌阁/东关街周边",
        default_lodging_poi="扬州香格里拉大酒店",
        fallback_lodging_pois=("扬州皇冠假日酒店",),
    ),
    "无锡": CityProfile(
        city="无锡",
        fallback_pois=("鼋头渚", "南长街", "惠山古镇", "寄畅园", "拈花湾", "灵山胜境", "蠡园", "无锡博物院"),
        free_open_terms=("南长街", "清名桥历史文化街区", "南禅寺"),
        climbing_terms=("惠山",),
        food_clues=("无锡小笼包", "酱排骨", "太湖三白", "玉兰饼", "清水油面筋", "阳春面", "银丝面"),
        default_lodging_area="三阳广场/南禅寺地铁周边",
        default_lodging_poi="无锡君来洲际酒店",
        fallback_lodging_pois=("无锡大饭店",),
    ),
    "天津": CityProfile(
        city="天津",
        fallback_pois=("五大道", "意式风情区", "古文化街", "瓷房子", "天津之眼", "静园", "解放桥", "天津博物馆", "西北角"),
        free_open_terms=("五大道", "意式风情区", "古文化街", "海河沿岸", "西北角", "滨江道"),
        climbing_terms=("盘山", "黄崖关长城"),
        food_clues=("煎饼果子", "狗不理包子", "十八街麻花", "耳朵眼炸糕", "锅巴菜", "津菜", "熟梨糕"),
        default_lodging_area="滨江道/和平路地铁周边",
        default_lodging_poi="天津利顺德大饭店",
        fallback_lodging_pois=("天津瑞吉金融街酒店",),
    ),
    "哈尔滨": CityProfile(
        city="哈尔滨",
        fallback_pois=("中央大街", "圣索菲亚教堂", "太阳岛风景区", "防洪纪念塔", "老道外中华巴洛克", "冰雪大世界", "哈尔滨极地公园"),
        free_open_terms=("中央大街", "防洪纪念塔", "老道外中华巴洛克", "斯大林公园"),
        climbing_terms=("松花江观光索道", "亚布力"),
        food_clues=("锅包肉", "铁锅炖", "红肠", "马迭尔冰棍", "俄式西餐", "杀猪菜", "烤冷面", "冻梨"),
        default_lodging_area="中央大街/友谊路地铁周边",
        default_lodging_poi="哈尔滨富力丽思卡尔顿酒店",
        fallback_lodging_pois=("哈尔滨索菲特大酒店",),
    ),
    "福州": CityProfile(
        city="福州",
        fallback_pois=("三坊七巷", "上下杭", "烟台山", "林则徐纪念馆", "镇海楼", "福建省博物院", "西湖公园"),
        free_open_terms=("三坊七巷", "上下杭", "烟台山", "达明美食街"),
        climbing_terms=("鼓山", "福道"),
        food_clues=("佛跳墙", "鱼丸", "肉燕", "捞化", "锅边糊", "芋泥", "荔枝肉"),
        default_lodging_area="东街口/三坊七巷地铁周边",
        default_lodging_poi="福州西湖大酒店",
        fallback_lodging_pois=("福州三迪希尔顿酒店",),
    ),
    "泉州": CityProfile(
        city="泉州",
        fallback_pois=("开元寺", "西街", "钟楼", "天后宫", "关岳庙", "洛阳桥", "蟳埔村", "泉州海外交通史博物馆"),
        free_open_terms=("开元寺", "西街", "钟楼", "天后宫", "关岳庙", "洛阳桥", "蟳埔村", "中山路"),
        climbing_terms=("清源山",),
        food_clues=("面线糊", "姜母鸭", "润饼菜", "土笋冻", "四果汤", "石花膏", "肉粽", "牛肉羹"),
        default_lodging_area="西街/钟楼周边",
        default_lodging_poi="泉州悦华酒店",
        fallback_lodging_pois=("泉州泰禾洲际酒店",),
    ),
    "三亚": CityProfile(
        city="三亚",
        fallback_pois=("亚龙湾", "天涯海角", "大东海", "三亚湾", "椰梦长廊", "南山文化旅游区", "蜈支洲岛"),
        free_open_terms=("大东海", "三亚湾", "椰梦长廊", "亚龙湾"),
        climbing_terms=("鹿回头", "亚龙湾热带天堂森林公园"),
        island_long_walk_terms=("蜈支洲岛",),
        food_clues=("清补凉", "抱罗粉", "椰子鸡", "糟粕醋", "文昌鸡", "海鲜", "海南粉", "后安粉"),
        default_lodging_area="大东海/三亚湾周边",
        default_lodging_poi="三亚亚龙湾万豪度假酒店",
        fallback_lodging_pois=("三亚银泰阳光度假酒店",),
    ),
    "乌鲁木齐": CityProfile(
        city="乌鲁木齐",
        fallback_pois=("新疆国际大巴扎", "新疆维吾尔自治区博物馆", "红山公园", "乌鲁木齐人民公园", "水磨沟风景区", "天山天池", "新疆古生态园", "南山风景区"),
        free_open_terms=("新疆国际大巴扎", "红山公园", "乌鲁木齐人民公园", "水磨沟风景区", "南山风景区"),
        climbing_terms=("天山大峡谷", "博格达峰"),
        food_clues=("大盘鸡", "烤包子", "手抓羊肉", "羊肉串", "抓饭", "拌面", "馕坑肉"),
        default_lodging_area="友好商圈/南湖广场地铁周边",
        default_lodging_poi="乌鲁木齐康莱德酒店",
        fallback_lodging_pois=("乌鲁木齐环球国际大酒店",),
    ),
    "拉萨": CityProfile(
        city="拉萨",
        fallback_pois=("布达拉宫", "大昭寺", "八廓街", "罗布林卡", "色拉寺", "哲蚌寺", "宗角禄康公园", "药王山"),
        free_open_terms=("八廓街", "布达拉宫广场", "宗角禄康公园", "药王山"),
        morning_critical_terms=("布达拉宫",),
        food_clues=("藏面", "甜茶", "酥油茶", "牦牛肉", "糌粑", "藏餐"),
        default_lodging_area="八廓街/布达拉宫周边",
        default_lodging_poi="拉萨瑞吉度假酒店",
        fallback_lodging_pois=("拉萨圣地天堂洲际大饭店",),
    ),
    "香港": CityProfile(
        city="香港",
        fallback_pois=("维多利亚港", "太平山顶", "凌霄阁", "星光大道", "尖沙咀", "中环", "铜锣湾", "香港故宫文化博物馆", "香港时代广场"),
        free_open_terms=("维多利亚港", "星光大道", "尖沙咀", "中环", "铜锣湾"),
        default_lodging_area="尖沙咀/铜锣湾地铁周边",
        default_lodging_poi="香港半岛酒店",
        fallback_lodging_pois=("香港逸东酒店",),
    ),
}


_CITY_FALLBACK_POIS: dict[str, tuple[str, ...]] = {
    city: profile.fallback_pois for city, profile in CITY_PROFILES.items()
}

_FREE_OPEN_SIGHT_TERMS: frozenset[str] = frozenset(
    term for profile in CITY_PROFILES.values() for term in profile.free_open_terms
)

_CLIMBING_POI_TERMS: frozenset[str] = frozenset(
    term for profile in CITY_PROFILES.values() for term in profile.climbing_terms
)

_ISLAND_LONG_WALK_TERMS: frozenset[str] = frozenset(
    term for profile in CITY_PROFILES.values() for term in profile.island_long_walk_terms
)

_MORNING_CRITICAL_TERMS: frozenset[str] = frozenset(
    {
        "莫高窟",
        *(term for profile in CITY_PROFILES.values() for term in profile.morning_critical_terms),
    }
)

_SHARED_GENERIC_LANDMARKS: frozenset[str] = frozenset({
    "人民公园", "中山公园", "人民广场", "城隍庙", "钟楼", "鼓楼",
    "文庙", "滨江公园", "中央公园", "西湖公园", "西街", "中山路", "东湖",
})

_NON_CLIMBING_EXCEPTIONS: frozenset[str] = frozenset({
    "孤山", "寒山寺", "中山公园", "七里山塘", "山塘街", "象鼻山",
})

_RESERVATION_REQUIRED_OPEN_EXCEPTIONS: frozenset[str] = frozenset({
    "天安门广场", "橘子洲", "中山陵",
})

_MUSEUM_KEYWORD = re.compile(r"(?:博物馆|博物院|美术馆|纪念馆|科技馆|规划馆|展览馆|故居)")

_NON_POI_SIGHT_TERMS: frozenset[str] = frozenset({
    "评弹", "苏州评弹", "昆曲", "手摇船", "摇橹船", "画舫", "游船",
    "汉服", "旗袍", "旅拍", "妆造", "文艺小巷", "小巷", "支巷",
    "市集", "茶馆", "面馆", "咖啡馆", "苏式面", "焖肉面", "爆鱼面",
    "三虾面", "蟹黄面", "生煎", "小吃", "美食", "老字号", "特产",
    "老城区", "古城区", "姑苏区", "护城河", "古运河", "现代风光",
    "网红市集", "网红美学市集", "美食街", "小吃街", "商业街", "步行街",
    "历史街区", "历史文化街区", "风景名胜区", "景区", "园林", "古典园林",
    "江南园林", "苏州园林", "周边园林", "老街", "古街", "主街", "景区主街",
    "博物馆", "本馆", "水乡", "茶馆评弹", "特色体验", "当地特色",
    "午休", "午间休息", "回酒店休息", "酒店休息", "自由活动", "城市漫步",
    "市区地标建筑", "乌鲁木齐市区地标建筑", "地标建筑", "市区地标", "天池湖",
})

_NON_POI_GATE_OR_ACTION = re.compile(
    r"(?:入园|入口|出口|检票口|游客中心|售票处|售票口|大门|正门|[东西南北]门|检票|取票|排队|安检|乘船|观光车|摆渡车)$"
)

_NON_POI_FACILITY_SUFFIX = re.compile(
    r"(?:写字楼|教学楼|办公楼|居民楼|航站楼|候机楼|候车厅|停车场|服务区|加油站|收费站|"
    r"地铁站|火车站|高铁站|汽车站|客运站|公交站|机场|酒店|宾馆|民宿|客栈|餐厅|饭店|"
    r"商场|超市|医院|银行|学校|小区|公寓|大厦)$"
)

_NON_POI_VERB_PREFIX = re.compile(
    r"^(?:可在|感受|返回|回到|来到|走进|穿过|环绕|俯瞰|眺望|远离|沿着|欣赏|适合|如果|或者|还有|市区地标|地标建筑|抵达|到达)"
)

_NOISE_CANDIDATE_TOKENS = re.compile(
    r"可以|前往|打卡|体验|或者|如果|适合|重点|避开|拍照|漫游|美食|游玩|游览|建议|推荐|攻略|路线|规划|预约|闭馆|时间|可在|感受|地标建筑"
)

_GENERIC_CLIMBING_PATTERN = re.compile(
    r"(?:爬山|登山|徒步|索道|缆车|山顶|主峰|高峰|观景台|峡谷|山脉)$"
    r"|(?:^|[\u4e00-\u9fff]{1,5})(?:峰|岭|崖|峡)$"
)

_GENERIC_FREE_OPEN_SUFFIX = re.compile(
    r"(?:步行街|老街|古街|大街|广场|沙滩|海滩|江滩|绿道|生态廊道|胡同|市集|商业街|风情区|艺术区)$"
)

_EXTRA_KNOWN_LANDMARKS: tuple[str, ...] = (
    "山塘街", "东方之门", "网师园", "沧浪亭", "虎丘", "寒山寺",
    "苏州博物馆（本馆）", "苏州博物馆本馆", "苏州博物馆",
    "拱宸桥", "西溪湿地", "灵隐寺", "岳王庙", "曲院风荷", "花港观鱼", "柳浪闻莺", "清河坊",
    "望江楼公园", "东郊记忆", "成都大熊猫繁育研究基地", "太古里",
    "静安寺", "思南公馆", "朱家角", "东方明珠", "东方明珠广播电视塔",
    "秦始皇兵马俑博物馆", "兵马俑", "天安门广场", "故宫", "中山陵", "云冈石窟",
)

_ALL_KNOWN_LANDMARKS: tuple[str, ...] = tuple(
    sorted(
        {
            *_EXTRA_KNOWN_LANDMARKS,
            *(poi for p in CITY_PROFILES.values() for poi in p.fallback_pois),
            *(poi for p in CITY_PROFILES.values() for poi in p.free_open_terms),
            *(poi for p in CITY_PROFILES.values() for poi in p.climbing_terms),
            *(poi for p in CITY_PROFILES.values() for poi in p.island_long_walk_terms),
            *(poi for p in CITY_PROFILES.values() for poi in p.morning_critical_terms),
        },
        key=lambda item: (-len(item), item),
    )
)

_KNOWN_LANDMARK_ALTS = "|".join(re.escape(name) for name in _ALL_KNOWN_LANDMARKS)
_LANDMARK_POI_PATTERN = re.compile(
    r"(?<![\u4e00-\u9fff])("
    rf"{_KNOWN_LANDMARK_ALTS}"
    r"|[\u4e00-\u9fff]{2,8}(?:博物馆(?:（本馆）|本馆)?|博物院|美术馆|纪念馆|科技馆|规划馆|故居|"
    r"遗址(?:公园)?|湿地(?:公园)?|国家公园|森林公园|主题公园|公园|广场|步行街|"
    r"文创园|文创街区|文创公园|创意园|创意文化园|古镇|古村|古城|古街|老街|御街|直街|"
    r"书院|城墙|钟楼|鼓楼|炮台|栈桥|沙滩|海滩|石窟|植物园|动物园|海洋馆|水族馆|艺术区)"
    r"|[\u4e00-\u9fff]{2,5}(?:[一二三四五六七八九十]街|山塘|市集|草堂|基地|寺|塔|湖|园|林|阁|祠)"
    r")"
)

_EXTRA_FOOD_CLUES: tuple[str, ...] = (
    "刀削面", "牛肉粉", "瓦罐汤", "拌粉", "冷粉", "牛骨粉", "浑源凉粉", "碱水粑",
    "冷面", "牛肉拉面", "手抓羊肉", "大盘鸡", "烤包子", "羊肉串", "过油肉",
    "胡辣汤", "烩面", "灌汤包", "锅贴", "烧麦", "烤冷面",
)

_ALL_FOOD_TERMS: tuple[str, ...] = tuple(
    sorted(
        {
            *_EXTRA_FOOD_CLUES,
            *(term for profile in CITY_PROFILES.values() for term in profile.food_clues),
        },
        key=lambda item: (-len(item), item),
    )
)

_FOOD_CLUE_PATTERN = re.compile(
    "(" + "|".join(re.escape(term) for term in _ALL_FOOD_TERMS) + ")"
)

_GENERIC_FOOD_CONTEXT_PATTERN = re.compile(
    r"(?:必吃|推荐品尝|推荐尝|品尝|尝尝|特色美食[：:、]?|当地小吃[：:、]?|特色小吃[：:、]?|招牌[：:]?)\s*"
    r"([\u4e00-\u9fff]{2,6}"
    r"(?:面|粉|饺|包|糕|粥|饼|汤|鸭|鱼|肉|锅|鸡|虾|蟹|菜|茶|粿|馍|豆腐|米线|丸子|肠粉|煎|馄饨|抄手|烧卖))"
)
_GENERIC_FOOD_SKIP: frozenset[str] = frozenset({
    "当地小吃", "特色美食", "特色小吃", "当地特色", "特色菜", "风味菜", "家常菜",
    "正餐", "早餐", "午餐", "晚餐", "夜宵", "美食", "小吃", "茶馆", "面馆", "老字号",
})
_GENERIC_FOOD_STRIP_PREFIX = re.compile(r"^(?:的|了|点|些|碗|份|盘|当地|特色|招牌|各种|传统)+")
_GENERIC_FOOD_NOISE = re.compile(r"可以|前往|或者|如果|避免|建议|攻略|酒店|景点|美食|小吃")


def normalize_city_key(city: str) -> str:
    """Return stripped canonical city name without trailing 市."""
    return str(city or "").strip().removesuffix("市")


def city_fallback_pois(city: str) -> tuple[str, ...]:
    """Return ordered fallback POIs for a catalog city, or empty tuple when uncatalogued."""
    profile = CITY_PROFILES.get(normalize_city_key(city))
    return profile.fallback_pois if profile else ()


def default_lodging_area(city: str) -> str:
    """Return a city-specific subway/commercial lodging district hint."""
    city_key = normalize_city_key(city)
    profile = CITY_PROFILES.get(city_key)
    if profile and profile.default_lodging_area:
        return profile.default_lodging_area
    return f"{city_key}地铁沿线核心商圈周边" if city_key else "市区核心商圈周边"


def default_lodging_poi_candidates(city: str) -> tuple[str, ...]:
    """Return ordered primary + backup geocodable lodging POI names for a domestic city."""
    city_key = normalize_city_key(city)
    profile = CITY_PROFILES.get(city_key)
    if profile and (profile.default_lodging_poi or profile.fallback_lodging_pois):
        return tuple(
            dict.fromkeys(
                name
                for name in (profile.default_lodging_poi, *profile.fallback_lodging_pois)
                if name
            )
        )
    if city_key:
        return (f"{city_key}宾馆", f"{city_key}大酒店", f"{city_key}饭店")
    return ("国宾馆",)


def default_lodging_poi(city: str) -> str:
    """Return a geocodable landmark lodging POI name for a domestic city."""
    return default_lodging_poi_candidates(city)[0]


def apply_city_sight_alias(name: str, city: str) -> str:
    """Expand short city-specific museum aliases when needed for unambiguous Amap lookup."""
    profile = CITY_PROFILES.get(normalize_city_key(city))
    if not profile or not profile.aliases:
        return name
    for short_name, canonical in profile.aliases:
        if name == short_name:
            return canonical
    return name


def is_other_city_landmark(name: str, allowed_cities: Iterable[str]) -> bool:
    """True when ``name`` unambiguously belongs to a catalog city outside ``allowed_cities``."""
    text = str(name or "").strip()
    if not text:
        return False
    allowed = {normalize_city_key(c) for c in allowed_cities if normalize_city_key(c)}

    for city_key in allowed:
        profile = CITY_PROFILES.get(city_key)
        if profile and any(
            place_matches(text, poi) or place_matches(poi, text)
            for poi in profile.fallback_pois
        ):
            return False

    for other_city, profile in CITY_PROFILES.items():
        if other_city in allowed:
            continue
        if text.startswith(other_city) and len(text) > len(other_city):
            return True
        matched_poi = next(
            (
                poi
                for poi in profile.fallback_pois
                if place_matches(text, poi) or place_matches(poi, text)
            ),
            None,
        )
        if matched_poi is not None:
            if text in _SHARED_GENERIC_LANDMARKS or (
                matched_poi in _SHARED_GENERIC_LANDMARKS and not text.startswith(other_city)
            ):
                continue
            return True
    return False


def is_climbing_sight(name: str) -> bool:
    """True for hills, mountains, cableways, or climbing trails when avoiding climbs."""
    text = str(name or "").strip()
    if not text:
        return False
    if text in _NON_CLIMBING_EXCEPTIONS or any(
        place_matches(text, exc) or place_matches(exc, text)
        for exc in _NON_CLIMBING_EXCEPTIONS
    ):
        return False
    return bool(
        any(term in text for term in _CLIMBING_POI_TERMS)
        or _GENERIC_CLIMBING_PATTERN.search(text)
    )


def is_island_long_walk_sight(name: str) -> bool:
    """True for island or long-causeway loops that conflict with tight walking caps."""
    text = str(name or "").strip()
    return bool(text and any(term in text for term in _ISLAND_LONG_WALK_TERMS))


def is_free_open_sight(name: str, tips: str = "") -> bool:
    """True when a sight is open-access without ticket reservation requirements."""
    text = str(name or "").strip()
    tips_text = str(tips or "").strip()
    if not text:
        return False
    if any(
        place_matches(text, req) or place_matches(req, text)
        for req in _RESERVATION_REQUIRED_OPEN_EXCEPTIONS
    ):
        return False
    if tips_text and re.search(r"无需预约|免预约|不用预约|免费开放", tips_text):
        return True
    if any(
        place_matches(text, free_name) or place_matches(free_name, text)
        for free_name in _FREE_OPEN_SIGHT_TERMS
    ):
        return True
    return bool(
        _GENERIC_FREE_OPEN_SUFFIX.search(text)
        and not _MUSEUM_KEYWORD.search(text)
        and not re.search(r"景区|园林|故居|石窟|陵|寺", text)
    )


def is_morning_critical_sight(name: str) -> bool:
    """True for flagship sights best scheduled on an unhurried morning slot."""
    text = str(name or "").strip()
    if not text:
        return False
    if re.search(
        r"熊猫(?:繁育研究)?基地|大熊猫.*基地|兵马俑|故宫(?:博物院)?|陕西历史博物馆|南京博物院|莫高窟",
        text,
    ):
        return True
    return any(
        place_matches(text, term) or place_matches(term, text)
        for term in _MORNING_CRITICAL_TERMS
    )


def extract_food_clues_from_corpus(
    corpus: str, city: str = "", *, limit: int = 4
) -> list[str]:
    """Extract specialty dish clues from Diandian & RedNote text across any city."""
    if not corpus:
        return []
    city_key = normalize_city_key(city)
    profile = CITY_PROFILES.get(city_key)
    local_set = set(profile.food_clues) if profile else set()

    local_hits: list[str] = []
    other_hits: list[str] = []
    seen: set[str] = set()
    for match in _FOOD_CLUE_PATTERN.finditer(corpus):
        term = match.group(1).strip()
        if term == "蟹黄面" and "并不常吃" in corpus:
            continue
        if not term or term in seen:
            continue
        seen.add(term)
        if local_set and term in local_set:
            local_hits.append(term)
        else:
            other_hits.append(term)

    ordered = [*local_hits, *other_hits]
    if len(ordered) < limit and (len(ordered) < 2 or not local_hits):
        for match in _GENERIC_FOOD_CONTEXT_PATTERN.finditer(corpus):
            cand = _GENERIC_FOOD_STRIP_PREFIX.sub("", match.group(1).strip())
            if (
                not 2 <= len(cand) <= 6
                or cand in _GENERIC_FOOD_SKIP
                or cand in seen
                or _GENERIC_FOOD_NOISE.search(cand)
            ):
                continue
            seen.add(cand)
            ordered.append(cand)
            if len(ordered) >= limit:
                break
    return ordered[:limit]
