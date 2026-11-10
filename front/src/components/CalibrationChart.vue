<script setup>
/* ============================================================================
   置信度分桶 —— 模型自报置信度与实际命中率是否一致

   横轴为等分 10 桶的自报置信度，纵轴为该桶 Top-1 实际命中率；
   45° 线即完美校准，落在线下为过度自信。
   下方细带为样本占比（同横轴）：不加它，曲线只略低于对角线像「校准尚可」，
   而样本其实高度集中在最高桶。
   取 RBT3 的置信度，因为 ESCALATE_AT = 0.70 就是从这个数上读的。
   ========================================================================= */
import { computed } from 'vue'

const props = defineProps({
  cal: { type: Object, required: true },
  /** 升级线（0.70）。画在图上，读的人才知道那个阈值切在哪一桶 */
  escalateAt: { type: Number, default: null },
})

// 画布单位，不是像素。SVG 靠 viewBox 缩放，所以下面所有数字都不随屏幕变。
const W = 860
const X0 = 50
const X1 = 846
const Y0 = 22
const Y1 = 200
const PLOT_H = Y1 - Y0
const RB0 = 226
const RB1 = 248
const TICK_Y = 264

const g = computed(() => {
  const bins = props.cal.bins
  const n = bins.length || 1
  const slot = (X1 - X0) / n
  return { bins, n, slot, barW: Math.min(48, slot - 16) }
})

/** 置信度（0~1）→ 画布 x。10 个桶刚好铺满，所以是线性映射 */
const xOf = (conf) => X0 + conf * (X1 - X0)
/** 任何 0~1 的值 → 画布 y */
const yOf = (v) => Y1 - v * PLOT_H
/** 第 i 个桶的中心 */
const centerOf = (i) => X0 + (i + 0.5) * g.value.slot

const barW = computed(() => g.value.barW)

/** 顶端圆角、底端贴在基线上的柱子（SVG 的 rect 只能四角同时圆） */
function barPath(x, y, w, h, r = 4) {
  const rr = Math.max(0, Math.min(r, h, w / 2))
  const f = (v) => Number(v.toFixed(2))
  return `M${f(x)},${f(y + h)} L${f(x)},${f(y + rr)} ` +
    `Q${f(x)},${f(y)} ${f(x + rr)},${f(y)} ` +
    `L${f(x + w - rr)},${f(y)} Q${f(x + w)},${f(y)} ${f(x + w)},${f(y + rr)} ` +
    `L${f(x + w)},${f(y + h)} Z`
}

const bars = computed(() => g.value.bins.map((b, i) => {
  const c = centerOf(i)
  const x = c - barW.value / 2
  return {
    key: i,
    d: b.acc === null ? '' : barPath(x, yOf(b.acc), barW.value, b.acc * PLOT_H),
    label: b.acc === null ? null : b.acc.toFixed(2),
    labelX: c,
    labelY: b.acc === null ? 0 : yOf(b.acc) - 6,
  }
}))

/** 样本占比带：按占比最大值归一而非 100%，否则大小占比在 22 单位高的带里都挤成线 */
const ribbon = computed(() => {
  const max = Math.max(...g.value.bins.map((b) => b.share), 1e-9)
  const h = RB1 - RB0
  const barsOut = g.value.bins.map((b, i) => {
    const w = barW.value
    return { key: i, x: centerOf(i) - w / 2, y: RB1 - (b.share / max) * h,
             w, h: (b.share / max) * h }
  })
  const top = g.value.bins.reduce((a, b) => (b.share > a.share ? b : a), g.value.bins[0])
  return { bars: barsOut, topShare: top.share, topX: centerOf(g.value.bins.indexOf(top)) }
})

/** 每条样本桶的悬停提示。命中区是整列（比柱子大），所以好点 */
const hits = computed(() => g.value.bins.map((b, i) => ({
  key: i,
  x: X0 + i * g.value.slot,
  w: g.value.slot,
  title: `${b.lo.toFixed(1)}–${b.hi.toFixed(1)}　${b.n.toLocaleString()} 条`
    + `（占 ${(b.share * 100).toFixed(1)}%）\n`
    + (b.n ? `实际正确率 ${(b.acc * 100).toFixed(1)}%　平均把握 ${b.mean_conf.toFixed(2)}`
           : '这一桶没有样本'),
})))

const escalateX = computed(() =>
  props.escalateAt === null ? null : xOf(props.escalateAt))

const summary = computed(() => {
  const top = g.value.bins[g.value.bins.length - 1]
  return `${props.cal.n.toLocaleString()} 条样本按置信度分成 10 桶，`
    + `最高一桶占 ${(top.share * 100).toFixed(1)}%，`
    + `该桶实际正确率 ${(top.acc * 100).toFixed(1)}%。`
})
</script>

<template>
  <figure class="fig">
    <figcaption class="head">
      <h3>置信度分桶</h3>
      <ul class="legend">
        <li><span class="sw sw-bar" />实际正确率</li>
        <li><span class="sw sw-line" />完美校准</li>
        <li><span class="sw sw-ribbon" />样本占比</li>
      </ul>
    </figcaption>

    <svg :viewBox="`0 0 ${W} 276`" role="img" :aria-label="summary">
      <!-- 刻度：只留 0.5 和 1.0 两条，把纵轴的量纲钉住，其余交给柱子上的数 -->
      <g class="grid">
        <line :x1="X0" :x2="X1" :y1="yOf(1)" :y2="yOf(1)" />
        <line :x1="X0" :x2="X1" :y1="yOf(0.5)" :y2="yOf(0.5)" />
      </g>
      <g class="tick">
        <text :x="X0 - 8" :y="yOf(1) + 4">1.0</text>
        <text :x="X0 - 8" :y="yOf(0.5) + 4">0.5</text>
      </g>

      <!-- 45° 参考线：置信度 = 实际正确率。落在它下面就是过度自信 -->
      <line class="diagonal" :x1="X0" :y1="Y1" :x2="X1" :y2="Y0" />

      <!-- 柱子 -->
      <g class="bars">
        <path v-for="b in bars" :key="b.key" :d="b.d" />
      </g>
      <g class="value">
        <text v-for="b in bars" v-show="b.label" :key="b.key"
              :x="b.labelX" :y="b.labelY">{{ b.label }}</text>
      </g>

      <!-- 升级线：标出阈值在置信度横轴上的位置 -->
      <template v-if="escalateX !== null">
        <line class="threshold" :x1="escalateX" :x2="escalateX" :y1="Y0" :y2="Y1" />
        <text class="threshold-lbl" :x="escalateX" :y="Y0 - 6">
          升级线 {{ escalateAt.toFixed(2) }}
        </text>
      </template>

      <!-- 样本占比。它自己的量纲，所以只标一个最高值当标尺 -->
      <g class="ribbon">
        <rect v-for="r in ribbon.bars" :key="r.key"
              :x="r.x" :y="r.y" :width="r.w" :height="r.h" />
      </g>
      <line class="axis-line" :x1="X0" :x2="X1" :y1="RB1" :y2="RB1" />
      <text class="ribbon-lbl" :x="X0" :y="RB0 - 6">样本占比</text>
      <text class="ribbon-max" :x="ribbon.topX" :y="RB0 - 6">
        {{ (ribbon.topShare * 100).toFixed(1) }}%
      </text>

      <!-- 横轴：桶的边界 -->
      <g class="tick">
        <template v-for="k in 6" :key="k">
          <line :x1="xOf((k - 1) / 5)" :x2="xOf((k - 1) / 5)"
                :y1="RB1" :y2="RB1 + 5" />
          <text class="mid" :x="xOf((k - 1) / 5)" :y="TICK_Y">
            {{ ((k - 1) / 5).toFixed(1) }}
          </text>
        </template>
      </g>

      <!-- 整列都是命中区，柱子太细不好点。原生 <title> 就够了，
           这张图不需要跟着鼠标跑的自定义浮层 -->
      <g class="hit">
        <rect v-for="h in hits" :key="h.key" :x="h.x" :y="Y0" :width="h.w"
              :height="RB1 - Y0"><title>{{ h.title }}</title></rect>
      </g>
    </svg>
  </figure>
</template>

<style scoped>
.fig {
  margin: 0;
}

.head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

h3 {
  font-size: 15px;
  font-weight: 700;
}

.legend {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
  margin: 0;
  padding: 0;
  list-style: none;
  font-size: 12px;
  color: var(--ink-2);
}

.legend li {
  display: flex;
  align-items: center;
  gap: 6px;
}

.sw {
  display: block;
  flex: none;
}

.sw-bar {
  width: 11px;
  height: 11px;
  border-radius: 3px 3px 0 0;
  background: var(--blue-3);
}

.sw-line {
  width: 14px;
  height: 0;
  border-top: 1.5px solid var(--muted);
}

.sw-ribbon {
  width: 11px;
  height: 7px;
  background: var(--blue-1);
}

svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

/* 颜色全部走 token：暗色主题下色阶反向（越亮 = 量级越大），写死会翻车 */
.grid line {
  stroke: var(--rule);
  stroke-width: 1;
}

.axis-line {
  stroke: var(--rule-strong);
  stroke-width: 1;
}

/* 参考线用 --muted 而非 --rule-strong：后者面向分隔线，暗色主题下对比度不足 */
.diagonal {
  stroke: var(--muted);
  stroke-width: 1.5;
}

.bars path {
  fill: var(--blue-3);
}

.ribbon rect {
  fill: var(--blue-1);
}

.threshold {
  stroke: var(--accent-deep);
  stroke-width: 1.5;
  stroke-dasharray: 5 3;
}

.threshold-lbl {
  fill: var(--accent-deep);
  font-size: 11px;
  font-family: var(--mono);
  text-anchor: middle;
}

.tick text {
  fill: var(--muted);
  font-size: 11px;
  font-family: var(--mono);
  text-anchor: end;
}

.tick text.mid {
  text-anchor: middle;
}

.tick line {
  stroke: var(--rule-strong);
  stroke-width: 1;
}

.value text {
  fill: var(--ink);
  font-size: 11px;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  text-anchor: middle;
}

.ribbon-lbl,
.ribbon-max {
  font-size: 11px;
  font-family: var(--mono);
}

.ribbon-lbl {
  fill: var(--muted);
}

.ribbon-max {
  fill: var(--ink-2);
  text-anchor: middle;
}

.hit rect {
  fill: transparent;
}
</style>
