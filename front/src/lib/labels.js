/* ============================================================================
   类别清单 —— 拉一次，全局共用

   l1/l2 是完整类别清单（数组下标即类别编号）；hierarchy 是类别树，
   只含路径至少两段的类，比 l1 短，不能当清单用。
   接口只返回 slug，中文名在本文件 NAMES/L2_NAMES 维护，仅影响展示。
   ========================================================================= */
import { reactive } from 'vue'

import { getLabels } from '../api/client.js'

export const labels = reactive({
  l1: [],
  l2: [],
  hierarchy: {},
  loaded: false,
  error: false,
})

export async function loadLabels() {
  try {
    const data = await getLabels()
    labels.l1 = data.l1
    labels.l2 = data.l2
    labels.hierarchy = data.hierarchy
    labels.error = false
  } catch {
    // 类别清单拉不到不拦截识别主功能，只影响展示名；
    // 记一个标记，由 AppHeader 提示「清单不可用」。
    labels.error = true
  } finally {
    labels.loaded = true
  }
}

/* 一级类中文名，顺序与 data/L1_labels.txt 一致，便于核对。
   改类别体系后需同步补充；缺失项退回 prettify，不会渲染空白，但显示英文。 */
const NAMES = {
  news_society: '社会',
  news_politics: '政治',
  news_entertainment: '娱乐',
  news_finance: '财经',
  news_car: '汽车',
  news_sports: '体育',
  news_tech: '科技',
  digital: '数码',
  news_health: '健康',
  news_food: '美食',
  news_culture: '文化',
  news_travel: '旅游',
  news_history: '历史',
  emotion: '情感',
  news_edu: '教育',
  news_agriculture: '三农',
  news_essay: '随笔',
  news_home: '家居',
  news_fashion: '时尚',
  news_baby: '母婴',
  news_military: '军事',
  news_game: '游戏',
  news_design: '设计',
  science_all: '科学',
  news_photography: '摄影',
  news_house: '房产',
  news_comic: '动漫',
  news_politics_general: '时政',
  news_world: '国际',
  news_pet: '宠物',
  news_story: '故事',
  funny: '搞笑',
  news_career: '职场',
  government: '政务',
  news_astrology: '星座',
  news_psychology: '心理',
  news_media: '传媒',
  spring_festival: '春节',
  lottery: '彩票',
  technique: '技巧',
  news_collect: '收藏',
  general_positive: '正能量',
  buddhism: '佛学',
  news_traditional_culture: '传统文化',
  nineteenth: '十九大',
  public_welfare: '公益',
  news_life: '生活',
  fashion_wedding: '婚嫁',
  npc_cppcc: '两会',
  news_geomantic: '风水',
  news_local: '地方',
  news_nature: '自然',
  news_beauty: '美容',
  news_lieqi: '猎奇',
  immigration: '移民',
  fitness: '健身',
  million_hero: '百万英雄',
  comic: '漫画',
  career: '职业',
  business: '商业',
  movie: '电影',
  news_regimen: '养生',
  news_novel: '小说',
  news_others: '其他',
  positive_selfless: '无私',
  photography: '摄影',
  garbage: '垃圾',
  marvel: '漫威',
  news_discovery: '探索',
  gallery_all: '图集',
  design: '设计',
  gallery_story: '图说',
  video_society: '视频社会',
}

/* ============================================================================
   二级类中文名（313 个）

   原始数据标签字段只有英文 slug，仓库内无中英对照表，故只能手写。
   按父类分组、顺序与 data/hierarchy.txt 一致，便于核对且避免同名类串义；
   缺失项退回 prettify，显示英文但不会渲染空白。
   ========================================================================= */
const L2_NAMES = {
  /* --- digital 数码 --- */
  cellphone: '手机', hardware: '硬件', photography: '摄影', coolplay: '酷玩',
  appliances: '家电', digital_soft: '数码软件', operating_system: '操作系统',
  headset: '耳机', computer: '电脑', digital_evaluating: '数码评测', pad: '平板',
  robot: '机器人', UAV: '无人机', computer_peripheral: '电脑外设', router: '路由器',
  gaming_peripherals: '游戏外设', browser: '浏览器', input_method: '输入法',

  /* --- emotion 情感 --- */
  affection: '情感', jitang: '心灵鸡汤', marriage: '婚姻', low_grage_emotion: '负面情绪',

  /* --- fashion_wedding 婚嫁 --- */
  wedding: '婚礼',

  /* --- funny 搞笑 --- */
  marvel: '漫威', funny_article: '搞笑图文',

  /* --- general_positive 正能量 --- */
  inspiration: '励志', culture: '人文', selfless: '好人好事',

  /* --- lottery 彩票 --- */
  sports_lottery: '体育彩票',

  /* --- news_agriculture 三农 --- */
  farming: '农业', farmer: '农民', countryside: '农村', planting: '种植',
  animal_husbandry: '畜牧', forestry: '林业', fishery: '渔业',

  /* --- news_astrology 星座 --- */
  numerology: '命理', constellation_test: '星座测试',

  /* --- news_baby 母婴 --- */
  baby_growth: '宝宝成长', baby_nurturing: '育儿', pregnancy: '孕期',
  baby_nursing: '婴幼儿护理',

  /* --- news_car 汽车（39 个，最大的一支） --- */
  car_usage: '用车', domestic_car: '国产车', SUV: 'SUV', car_industry: '汽车行业',
  car_new_arrival: '新车上市', german_car: '德系车', car_guide: '购车指南',
  car_news: '汽车资讯', luxury_car: '豪华车', japanese_car: '日系车',
  american_car: '美系车', new_energy_car: '新能源车', car_exhibition: '车展',
  sports_car: '跑车', MPV: 'MPV', british_car: '英系车', commercial_car: '商用车',
  motorcycle: '摩托车',
  // huohua_* 与 car_usage / car_guide / car_evaluating 是同一话题的两套桶，
  // huohua 是数据集内部的来源标记而非话题；无公开词条可依，按 slug 音译，
  // 保留前缀以免与同名类别冲突。
  huohua_car_usage: '火花·用车', huohua_car_guide: '火花·导购',
  huohua_car_evaluating: '火花·评测',
  car_evaluating: '汽车评测',
  ltalian_car: '意系车',   // 源数据的拼写错误（ltalian / italian），slug 不动，只修显示名
  car_culture: '汽车文化', used_car: '二手车', french_car: '法系车',
  car_tech: '汽车科技', south_korean_car: '韩系车', intelligent_travel: '智能出行',
  unmanned: '无人驾驶', car_huabian: '汽车花边', touring_car: '旅行车',
  car_market: '汽车市场', car_travel: '自驾出行', car_modification: '汽车改装',
  car_rental: '租车', car_tiche: '提车作业', car_design: '汽车设计',
  car_pretty: '车模',

  /* --- news_career 职场 --- */
  career_planning: '职业规划',

  /* --- news_collect 收藏 --- */
  plaything: '文玩', jade: '玉石', ceramic: '陶瓷', stamp: '邮票', coins: '钱币',
  boccaro_teapot: '紫砂壶',

  /* --- news_comic 动漫 --- */
  manhua: '国漫', blood_cartoon: '血腥漫画', japan_cartoon: '日漫',
  animation: '动画', cosplay: 'COS', marvel_comics: '漫威漫画',
  west_cartoon: '欧美动漫', comicbook_exhibition: '漫展',

  /* --- news_culture 文化 --- */
  art: '艺术', reading: '阅读', historical_relic: '文物', traditional_chinese: '国学',
  architecture: '建筑', japanese_culture: '日本文化',

  /* --- news_design 设计 --- */
  industrial_design: '工业设计', ad_design: '广告设计', graphic_design: '平面设计',

  /* --- news_edu 教育 --- */
  edu_upgrade: '升学', art_education: '艺术教育', family_education: '家庭教育',
  study_abroad: '留学', philosophy: '哲学', online_education: '在线教育',
  ethical: '伦理',

  /* --- news_entertainment 娱乐 --- */
  film_tv: '影视', gossip: '八卦', music: '音乐', hk_taiwan_entertainment: '港台娱乐',
  vulgar: '低俗', variety: '综艺', japan_korea_entertainment: '日韩娱乐',
  west_entertainment: '欧美娱乐', drama: '电视剧', cross_talk: '相声',
  star_children: '星二代', stage_play: '话剧', sketch_comedy: '小品',
  opera: '戏曲', quyi: '曲艺',

  /* --- news_fashion 时尚 --- */
  dressing: '穿搭', cosmetology: '美容', luxury: '奢侈品', fashion_man: '男士时尚',

  /* --- news_finance 财经 --- */
  investment: '投资', financing: '理财', entrepreneurship: '创业',
  business_management: '经营管理', industrial_economy: '产业经济',
  macro_economic: '宏观经济', oil_price: '油价', hk_stock: '港股',
  business: '商业', marketing: '营销',

  /* --- news_food 美食 --- */
  menu: '菜谱', cooking_skill: '烹饪技巧', snack: '零食', seafood: '海鲜',
  wine_drinking: '酒水', dessert: '甜点', vegetables: '蔬菜', fruit: '水果',
  tea: '茶', coffee: '咖啡', catering_industry: '餐饮行业', western_food: '西餐',
  vegetarianism: '素食', food_culture: '饮食文化',

  /* --- news_game 游戏 --- */
  'e-sport': '电竞', mobile_game: '手游', online_game: '网游', 'e-game': '电玩',
  shooting_game: '射击游戏', role_playing_game: '角色扮演', game_industry: '游戏行业',
  sandbox_game: '沙盒游戏', adventure_game: '冒险游戏', sports_game: '体育游戏',
  action_game: '动作游戏', strategy_game: '策略游戏', table_game: '桌游',

  /* --- news_health 健康（26 个） --- */
  regimen: '养生', traditional_chinese_medicine: '中医', body_building: '健身',
  medicine: '医药', cancer: '癌症', daily_health: '日常保健',
  sexual_health: '两性健康', slimming: '减肥', angiocardiopathy: '心血管病',
  medical_news: '医疗资讯', respiratory_disease: '呼吸疾病',
  mental_health: '心理健康', paediatrics: '儿科', health_soft: '健康软文',
  oral_care: '口腔护理', plastic_surgery: '整形', flu: '流感',
  skin_disease: '皮肤病', cervical_spondylosis: '颈椎病',
  gastrointestinal_diseases: '肠胃病', infectious_disease: '传染病',
  prostate: '前列腺', heredity: '遗传', nursing: '护理',
  health_care_food: '保健食品', obstetric: '产科',

  /* --- news_history 历史 --- */
  chinese_history: '中国历史', military_history: '军事历史',
  archaeology: '考古', world_history: '世界历史',

  /* --- news_home 家居 --- */
  decoration: '装修', floriculture: '花卉', succulent: '多肉',
  home_decoration: '家居装饰', DIY: '手工DIY',

  /* --- news_house 房产 --- */
  house_market: '楼市', house_soft: '房产软文', house_renting: '租房',
  house_industry: '房产行业',

  /* --- news_military 军事 --- */
  weaponry: '武器装备', military_china: '中国军情', navy: '海军',
  military_world: '环球军事', air_force: '空军', army: '陆军',
  aerospace: '航空航天',

  /* --- news_pet 宠物 --- */
  dogs: '狗', cats: '猫', fishes: '鱼', birds: '鸟',

  /* --- news_politics 政治 --- */
  politics_law: '时政', high_court: '最高法', politics_supervision: '舆论监督',
  civil_servant: '公务员', taiwan_politics: '台湾时政', family_planning: '计划生育',

  /* --- news_society 社会 --- */
  news_law: '法治', civil: '民事', weather: '天气',
  negative_energy_society: '社会负面', positive: '正能量', anecdotes: '奇闻趣事',
  food_security: '食品安全', rumor: '谣言', people_search: '寻人',

  /* --- news_sports 体育（31 个） --- */
  basketball: '篮球', football: '足球', fight: '格斗', running: '跑步',
  ping_pong: '乒乓球', olympic_games: '奥运会', sport_gossip: '体育八卦',
  volleyball: '排球', car_racing: '赛车', tennis: '网球', angling: '钓鱼',
  chess_card: '棋牌', hiking: '徒步', billiard: '台球', martial_arts: '武术',
  bicycle_exercise: '骑行', swimming: '游泳', badminton: '羽毛球',
  winter_sport: '冰雪运动', x_sports: '极限运动', winter_olympic: '冬奥会',
  mountaineering: '登山', skiing: '滑雪', golf: '高尔夫', diving: '潜水',
  gymnastics: '体操', sailing_sport: '帆船', america_football: '美式足球',
  weightlifting: '举重', baseball: '棒球', horse_racing: '赛马',

  /* --- news_story 故事 --- */
  ghost_story: '鬼故事',

  /* --- news_tech 科技 --- */
  internet: '互联网', artificial_intelligence: '人工智能', software: '软件',
  communication: '通信', internet_cellphone: '互联网手机',
  information_security: '信息安全', '3D_printing': '3D打印', maker: '创客',

  /* --- news_travel 旅游 --- */
  travel_industry: '旅游行业', self_driving_tour: '自驾游', travel_notes: '游记',
  travel_information: '旅游资讯', travel_guides: '旅游攻略', honeymoon_trip: '蜜月旅行',

  /* --- news_world 国际 --- */
  diplomacy: '外交', world_society: '国际社会',

  /* --- science_all 科学 --- */
  science: '科普', discovery: '发现', animal: '动物', astronomy: '天文',
  plant: '植物', mathematics: '数学', physics: '物理',
  atmospheric_science: '大气科学', bio_technology: '生物技术', chemistry: '化学',
  material_science: '材料科学', neuro_science: '神经科学',
  nuclear_technology: '核技术', geological: '地质', geography: '地理',
  transgene: '转基因', biomedical_science: '生物医学', oceanography: '海洋学',
  remote_sensing: '遥感',

  /* --- technique 技巧 --- */
  cloud_computing: '云计算', machine_learning: '机器学习',
  programming_language: '编程语言', search_engine: '搜索引擎', database: '数据库',
  natural_language_processing: '自然语言处理', algorithm: '算法',
  data_mining: '数据挖掘', distributed_computation: '分布式计算', DevOps: 'DevOps',
  virtual_machine: '虚拟机', NoSQL: 'NoSQL', text_editor: '文本编辑器',
}

/** slug → 好读一点的形式。两级中文表都没命中时，走到这里 */
function prettify(slug) {
  const bare = String(slug).replace(/^news_/, '').replace(/_/g, ' ')
  return bare.charAt(0).toUpperCase() + bare.slice(1)
}

/**
 * 类别 slug → 展示名。
 *
 * 先查一级再查二级：marvel / business / photography 同时存在于两级且当前同名，
 * 固定顺序以保证行为确定；二级同名类若要单独改名会被一级覆盖。
 */
export function labelName(slug) {
  if (!slug) return '—'
  return NAMES[slug] ?? L2_NAMES[slug] ?? prettify(slug)
}
