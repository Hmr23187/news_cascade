<script setup>
/* ============================================================================
   产品首页 —— 业务访客入口

   实验图表归【技术指标】页，本页只讲成本、人力与结果，首屏三个数均为成本口径。
   右侧面板挂载时用示例标题打一次真实接口，保证首帧显示真实结果。
   ========================================================================= */
import { computed, onMounted, ref } from 'vue'
import Composer from '../components/Composer.vue'
import LivePanel from '../components/LivePanel.vue'
import ResultPanel from '../components/ResultPanel.vue'
import { classify } from '../api/client.js'
import { SAMPLES } from '../lib/samples.js'
import { MS_L3, cascadeMs, savingRatio } from '../lib/cost.js'
import analytics from '../data/analytics.json'

const rc = analytics.risk_coverage

/** 线上生效的那个工作点（升级线 = 后端实际在用的阈值），不是网格里的第一个点 */
const online = computed(() =>
  rc.points.find(
    (p) => Math.abs(p.escalate_at - analytics.meta.thresholds.escalate_at) < 1e-9,
  ) ?? rc.points[0])

/* 延迟不在 analytics.json 里，是部署路径（nginx）实测 POST /api/v1/classify 的单条耗时：
   约 6ms，批量 10 条约 2.5ms/条。写死以避免首页为显示数字发请求，换机器需重测。 */
const LATENCY = '~6ms'

/** 三个数全部现算，重导 analytics 或改阈值后自动跟随。
 *  第一个数是算力节省而非教师调用率：便宜的两级每条都跑，调用率会低估成本；
 *  算力算法只在 lib/cost.js 一处维护。 */
const metrics = computed(() => {
  const p = online.value
  const shareOf = (k) => p.segments.find((s) => s.key === k)?.share ?? 0
  const saved = savingRatio(p.teacher_traffic, shareOf('l2'))

  return [
    { value: `${(saved * 100).toFixed(0)}%`, label: '算力节省' },
    { value: `${(p.answered_acc * 100).toFixed(1)}%`, label: '自动判定准确率' },
    { value: LATENCY, label: '单条响应' },
  ]
})

/** h1 里的百分比与下方指标同源现算，避免导入新数据后两处数字不一致。 */
const autoPct = computed(
  () => (1 - (online.value.segments.find((s) => s.key === 'rejected')?.share ?? 0)) * 100,
)

/* 三张卡讲成果（省算力、省人力、准确率口径），不是功能清单；每个数都带口径。
   数字全部现算，与首屏引用同一数据源，避免多处写死导致数字打架。 */
const cards = computed(() => {
  const p = online.value
  const shareOf = (k) => p.segments.find((s) => s.key === k)?.share ?? 0
  const human = shareOf('rejected')

  return [
    {
      title: '算力成本',
      body: `BERT 只处理 ${(p.teacher_traffic * 100).toFixed(1)}% 的样本，`
        + '其余由 fastText、TextCNN 和 RBT3 承担。'
        + `整条链单条模型耗时 ${cascadeMs(p.teacher_traffic, shareOf('l2')).toFixed(1)}ms，`
        + `单跑 BERT 为 ${MS_L3}ms。`,
    },
    {
      title: '判定准确率',
      body: `自动判定的 ${((1 - human) * 100).toFixed(1)}% 中准确率为 `
        + `${(p.answered_acc * 100).toFixed(1)}%。`
        + '该数字只统计系统给出结论的样本，拒识样本不计入分母，完整口径见技术指标页。',
    },
    {
      title: '人工复核',
      body: `${(human * 100).toFixed(1)}% 转人工复核，不进入自动流程。`
        + '拒识是设计中的出口，不是模型能力的缺陷。',
    },
  ]
})

const result = ref(null)
/** true = 用户自己提交过。只有这时候才铺开完整面板；
 *  开屏预取的那条只占右侧那块（不然第一帧就顶着一整屏细节）。 */
const submitted = ref(false)
const loading = ref(false)
const error = ref('')

onMounted(async () => {
  try {
    const [first] = await classify([SAMPLES[0].text], 3)
    result.value = first ?? null
  } catch {
    // 预取失败不弹错：用户还没做任何操作，弹一条红字只会莫名其妙。
    // 完整的报错留给下面真正提交时的那条路径。
    result.value = null
  }
})

async function onSubmit(text) {
  if (loading.value) return
  loading.value = true
  error.value = ''
  try {
    const [first] = await classify([text], 3)
    result.value = first ?? null
    submitted.value = true
  } catch (err) {
    error.value = err.message
    result.value = null
    submitted.value = false
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <section class="hero">
    <div class="hero-left">
      <!-- 这个 <br> 是故意的：中文没有词边界，浏览器会按字数硬切而劈开词语；
           断点放在逗号处（分句边界），与视觉堆叠式的换行不同。 -->
      <h1>新闻标题自动分频道，<br />{{ autoPct.toFixed(1) }}% 无需人工。</h1>
      <!-- 断点同样落在句子边界，避免浏览器在词中间硬切。
           正文点名每一级实际使用的模型，不用「轻量 / 更贵」这类角色代词；
           行宽按 54ch 控制，避免多折出一行孤字。 -->
      <p class="lede">
        fastText 与 TextCNN 各自判定，一致即采信，不一致升入 RBT3；<br class="wide" />
        仍不确定再升入 BERT，三级都无法给出可信结论时转人工复核。
      </p>

      <div class="metrics">
        <div v-for="m in metrics" :key="m.label" class="metric">
          <div class="metric-value">{{ m.value }}</div>
          <div class="metric-label">{{ m.label }}</div>
        </div>
      </div>

      <Composer :loading="loading" @submit="onSubmit" />
    </div>

    <div class="hero-right">
      <LivePanel :result="result" :loading="loading" :example="!submitted" />
    </div>
  </section>

  <p v-if="error" class="error" role="alert">
    <span class="eyebrow">识别失败</span>
    {{ error }}
  </p>

  <!-- 用户自己提交的结果：铺开完整决策链。
       和右上那块的分工是「一眼看明白」vs「展开看细节」，不是同一件事画两遍。 -->
  <ResultPanel v-if="submitted && result" :result="result" />

  <section class="cards">
    <article v-for="c in cards" :key="c.title" class="card">
      <h2>{{ c.title }}</h2>
      <p>{{ c.body }}</p>
    </article>
  </section>
</template>

<style scoped>
.hero {
  display: grid;
  grid-template-columns: 1.1fr 0.9fr;
  gap: 52px;
  padding: 52px 0 0;
  align-items: start;
}

/* 中文系统字体栈只有 400/700 两档，且项目不引 CDN 字体，细字重标题不可行；
   层级感靠克制的字号和负字距实现。 */
h1 {
  font-size: clamp(26px, 3.4vw, 38px);
  line-height: 1.3;
  letter-spacing: -0.02em;
  font-weight: 700;
}

.lede {
  margin-top: 18px;
  max-width: 54ch;
  font-size: 17px;
  line-height: 1.8;
  color: var(--ink-2);
}

/* 窄屏关闭手写 <br>：手机一行只排 18~20 个汉字，强制断点会提前结束首行，
   反而更容易劈开词语；交给浏览器自然折行即可。 */
@media (max-width: 560px) {
  .lede br.wide {
    display: none;
  }
}

/* 三个数：横向排，不用卡片包 —— 它们是一个句子里的三个词，
   各自加个边框反而像三块互不相干的东西 */
.metrics {
  display: flex;
  gap: 38px;
  margin-top: 30px;
  flex-wrap: wrap;
}

/* 30px 是页面里唯一的大字号，必须比周围明显大一截才形成层级；
   字号档位宁可少而拉开，不要挤在一起。 */
.metric-value {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: 30px;
  font-weight: 700;
  line-height: 1.1;
  letter-spacing: -0.03em;
  color: var(--accent-deep);
}

.metric-label {
  font-size: 13px;
  color: var(--muted);
  margin-top: 5px;
}

/* 右侧跟着滚：用户往下看卡片时，结果面板还在视野里 */
.hero-right {
  position: sticky;
  top: calc(60px + env(safe-area-inset-top, 0px) + 20px);
}

.error {
  margin-top: 34px;
  font-size: 13.5px;
  line-height: 1.7;
  color: var(--ink-2);
  border-left: 3px solid var(--danger);
  background: color-mix(in srgb, var(--danger) 8%, var(--panel));
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  padding: 10px 14px;
}

/* ---------- 能力卡片 ---------- */
.cards {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  margin-top: 72px;
}

/* 卡片不可点击，不加 hover 效果，避免「看起来可交互」误导用户。 */
.card {
  padding: 26px 24px;
  background: var(--panel);
  border: 1px solid var(--rule);
  border-radius: var(--radius);
}

.card h2 {
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.card p {
  margin-top: 10px;
  font-size: 15px;
  line-height: 1.8;
  color: var(--ink-2);
}

@media (max-width: 900px) {
  .hero {
    grid-template-columns: 1fr;
    gap: 36px;
  }
  .hero-right {
    position: static;
  }
  .cards {
    grid-template-columns: 1fr;
    margin-top: 52px;
  }
}
</style>
