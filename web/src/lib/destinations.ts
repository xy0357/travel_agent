export const destinationThemes = ["山水自然", "城市漫游", "历史人文", "海边度假"] as const;
export type DestinationTheme = typeof destinationThemes[number];

export interface DestinationIdea {
  id: string;
  name: string;
  region: string;
  theme: DestinationTheme;
  days: number;
  highlights: string;
}

export const destinationIdeas = [
  { id: "guilin", name: "桂林", region: "广西", theme: "山水自然", days: 4, highlights: "漓江山水、阳朔慢游" },
  { id: "chengdu", name: "成都", region: "四川", theme: "城市漫游", days: 3, highlights: "茶馆、市井与川味" },
  { id: "beijing", name: "北京", region: "北京", theme: "历史人文", days: 4, highlights: "故宫、胡同与长城" },
  { id: "sanya", name: "三亚", region: "海南", theme: "海边度假", days: 4, highlights: "沙滩、海湾与放松" },
  { id: "zhangjiajie", name: "张家界", region: "湖南", theme: "山水自然", days: 4, highlights: "山峰与森林" },
  { id: "chongqing", name: "重庆", region: "重庆", theme: "城市漫游", days: 3, highlights: "山城街巷、两江夜景" },
  { id: "xian", name: "西安", region: "陕西", theme: "历史人文", days: 3, highlights: "城墙、兵马俑与街区" },
  { id: "xiamen", name: "厦门", region: "福建", theme: "海边度假", days: 3, highlights: "海边步行、鼓浪屿" },
  { id: "huangshan", name: "黄山", region: "安徽", theme: "山水自然", days: 3, highlights: "山峰、云海与古村" },
  { id: "shanghai", name: "上海", region: "上海", theme: "城市漫游", days: 3, highlights: "外滩、街区与展览" },
  { id: "luoyang", name: "洛阳", region: "河南", theme: "历史人文", days: 3, highlights: "龙门石窟、古城街巷" },
  { id: "qingdao", name: "青岛", region: "山东", theme: "海边度假", days: 3, highlights: "海岸、老城与漫步" },
  { id: "dali", name: "大理", region: "云南", theme: "山水自然", days: 4, highlights: "洱海、古城与苍山" },
  { id: "changsha", name: "长沙", region: "湖南", theme: "城市漫游", days: 3, highlights: "湘江、街区与湘味" },
  { id: "datong", name: "大同", region: "山西", theme: "历史人文", days: 3, highlights: "云冈石窟、古城建筑" },
  { id: "weihai", name: "威海", region: "山东", theme: "海边度假", days: 3, highlights: "海岸线与轻松慢游" },
  { id: "lijiang", name: "丽江", region: "云南", theme: "山水自然", days: 4, highlights: "古城、山景与村落" },
  { id: "wuhan", name: "武汉", region: "湖北", theme: "城市漫游", days: 3, highlights: "江岸、东湖与早餐" },
  { id: "jingdezhen", name: "景德镇", region: "江西", theme: "历史人文", days: 3, highlights: "陶瓷、窑址与工作室" },
  { id: "beihai", name: "北海", region: "广西", theme: "海边度假", days: 3, highlights: "银滩、老街与海岛" },
  { id: "jiuzhaigou", name: "九寨沟", region: "四川", theme: "山水自然", days: 3, highlights: "湖泊、山谷与森林" },
  { id: "guangzhou", name: "广州", region: "广东", theme: "城市漫游", days: 3, highlights: "骑楼、珠江与早茶" },
  { id: "quanzhou", name: "泉州", region: "福建", theme: "历史人文", days: 3, highlights: "古城、建筑与街巷" },
  { id: "zhuhai", name: "珠海", region: "广东", theme: "海边度假", days: 3, highlights: "海岸步行与海岛" },
  { id: "enshi", name: "恩施", region: "湖北", theme: "山水自然", days: 4, highlights: "峡谷、山野与村落" },
  { id: "hangzhou", name: "杭州", region: "浙江", theme: "城市漫游", days: 3, highlights: "西湖、街区与茶园" },
  { id: "kaifeng", name: "开封", region: "河南", theme: "历史人文", days: 3, highlights: "古城与宋文化" },
  { id: "shantou", name: "汕头", region: "广东", theme: "海边度假", days: 3, highlights: "小公园、南澳与潮味" },
  { id: "shangrila", name: "香格里拉", region: "云南", theme: "山水自然", days: 4, highlights: "高原、湖泊与山景" },
  { id: "suzhou", name: "苏州", region: "江苏", theme: "城市漫游", days: 3, highlights: "园林、古街与水乡" },
  { id: "nanjing", name: "南京", region: "江苏", theme: "历史人文", days: 3, highlights: "城墙、博物馆与街区" },
  { id: "yantai", name: "烟台", region: "山东", theme: "海边度假", days: 3, highlights: "海岸、街区与蓬莱" },
] as const satisfies readonly DestinationIdea[];

export type DestinationId = typeof destinationIdeas[number]["id"];

export const destinationPrompt = (idea: DestinationIdea) => `想去${idea.name}玩${idea.days}天，对${idea.highlights}感兴趣。请帮我规划每天的安排与交通，并按实际同行人数分项估算费用；人数和日期还没确定，请标明需要补充的信息。开放时间、路线和票价请用真实来源核验。`;
