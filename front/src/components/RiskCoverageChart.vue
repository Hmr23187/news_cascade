<script setup>
/* ============================================================================
   系统准确率 vs BERT 调用率 —— 级联的核心取舍：在准确率不低于 BERT 单模型的
   前提下减少 BERT 调用，所以横轴是成本、纵轴是准确率。

   每个点都是真实跑一遍级联（与线上同一 run_cascade）的结果。纵轴从 0.84 起
   截断，否则 2.8 个点的差距会被压成平线；刻度值保留在图上标明真实量纲。
   ========================================================================= */
import { computed } from 'vue'

const props = defineProps({
  points: { type: Array, required: true },
  reference: { type: Object, required: true },
  /** 当前选中的点在 points 里的下标 */
  modelValue: { type: Number, required: true },
  /** 线上生效的那个升级线，用来标出「现在跑的就是这个点」 */
  onlineAt: { type: Number, default: null },
  rejectBelow: { type: Number, default: null },
})
const emit = defineEmits(['update:modelValue'])

const W = 860
const X0 = 52
const X1 = 846
const Y0 = 18
const Y1 = 196
const PLOT_H = Y1 - Y0
const RB0 = 220
const RB1 = 242
const TICK_Y = 258

/** 两轴定义域从数据推导，换模型后范围自动变化 */
const scale = computed(() => {
  const accs = props.points.map((p) => p.answered_acc)
  const traffic = props.points.map((p) => p.teacher_traffic)
  const rejects = props.points.map((p) => p.segments[3].share)

  return {
    yLo: Math.floor((Math.min(...accs) - 0.002) * 1000) / 1000,
    yHi: Math.ceil((Math.max(...accs, props.reference.oracle) + 0.002) * 1000) / 1000,
    xHi: Math.ceil(Math.max(...traffic) * 20) / 20,        // 0.05 一档
    rejects,
    rejectMax: Math.max(...rejects),
  }
})

const xOf = (v) => X0 + (v / scale.value.xHi) * (X1 - X0)
const yOf = (acc) => Y1 - ((acc - scale.value.yLo) / (scale.value.yHi - scale.value.yLo)) * PLOT_H
// 拒识带用自己的量纲（0 到最大拒识率），不与主曲线共用纵轴
const yOfReject = (r) => RB1 - (r / (scale.value.rejectMax || 1)) * (RB1 - RB0)

const curve = computed(() =>
  props.points.map((p) => `${xOf(p.teacher_traffic).toFixed(1)},${yOf(p.answered_acc).toFixed(1)}`).join(' '))

const dots = computed(() => props.points.map((p, i) => ({
  key: i, cx: xOf(p.teacher_traffic), cy: yOf(p.answered_acc), p,
})))

const active = computed(() => props.points[props.modelValue])
const activeXY = computed(() => ({
  x: xOf(active.value.teacher_traffic), y: yOf(active.value.answered_acc),
}))
const isOnline = computed(() =>
  props.onlineAt !== null && Math.abs(active.value.escalate_at - props.onlineAt) < 1e-9)

/** 拒识率带不从 x=0 起补：数据从第一个点开始，补线等于编造数据 */
const rejectArea = computed(() => {
  const pts = props.points.map((p, i) =>
    `${xOf(p.teacher_traffic).toFixed(1)},${yOfReject(scale.value.rejects[i]).toFixed(1)}`)
  const first = pts[0].split(',')[0]
  const last = pts[pts.length - 1].split(',')[0]
  return `M${pts.join(' L')} L${last},${RB1} L${first},${RB1} Z`
})

// 纵轴刻度：0.01 一档，落在定义域里的才画
const yTicks = computed(() => {
  const out = []
  for (let v = Math.ceil(scale.value.yLo * 100) / 100; v <= scale.value.yHi + 1e-9; v += 0.01) {
    out.push(Number(v.toFixed(2)))
  }
  return out
})

const xTicks = computed(() => {
  const out = []
  for (let v = 0; v <= scale.value.xHi + 1e-9; v += 0.05) out.push(Number(v.toFixed(2)))
  return out
})

/** 首次追平 BERT 单模型的点；不存在时不画，不编造交叉点 */
const crossing = computed(() => {
  const hit = props.points.find((p) => p.answered_acc >= props.reference.teacher_alone)
  if (!hit) return null
  return { x: xOf(hit.teacher_traffic), y: yOf(hit.answered_acc), p: hit }
})

/* 参照系口径必须写进图例：主曲线只统计系统给出结论的样本，参照线是 BERT 对
   全部样本的命中率。读数区同时显示两种准确率，避免误读为「已追平」。 */
const refs = computed(() => [
  { key: 'teacher', zh: 'BERT 单模型', value: props.reference.teacher_alone,
    hint: '每条样本都过 BERT · 全量口径', cls: 'r-teacher' },
  { key: 'oracle', zh: '理论上限', value: props.reference.oracle,
    hint: '正确答案总在候选集合内', cls: 'r-oracle' },
].map((r) => ({ ...r, y: yOf(r.value) })))

/** 命中区按相邻点中点切分：数据点左密右疏，等宽热区会在左侧重叠 */
const hits = computed(() => {
  const xs = dots.value.map((d) => d.cx)
  return dots.value.map((d, i) => {
    const left = i === 0 ? X0 : (xs[i - 1] + d.cx) / 2
    const right = i === xs.length - 1 ? X1 : (d.cx + xs[i + 1]) / 2
    const p = d.p
    return {
      key: d.key, x: left, w: right - left,
      title: `升级线 ${p.escalate_at.toFixed(2)}　BERT 调用率 ${(p.teacher_traffic * 100).toFixed(2)}%\n`
        + `系统准确率 ${(p.answered_acc * 100).toFixed(2)}%　`
        + `拒识 ${(p.segments[3].share * 100).toFixed(2)}%`,
    }
  })
})

/* 两个准确率都要露出：系统准确率 = 已判定样本内正确率（拒识不计），全量准确率
   = 全部样本内正确率（拒识算错）。只看前者会因分母不同误以为级联更准。 */
const readout = computed(() => [
  { zh: '系统准确率', v: (active.value.answered_acc * 100).toFixed(2) + '%' },
  { zh: '全量准确率', v: (active.value.overall_acc * 100).toFixed(2) + '%' },
  { zh: 'BERT 调用率', v: (active.value.teacher_traffic * 100).toFixed(2) + '%' },
  { zh: '拒识率', v: (active.value.segments[3].share * 100).toFixed(2) + '%' },
])
</script>

<template>
  <figure class="fig">
    <figcaption class="head">
      <div class="left">
        <h3>
          系统准确率 vs BERT 调用率
          <span v-if="isOnline" class="chip">线上工作点</span>
        </h3>
        <!-- 主曲线占一行图例用于说明纵轴口径：只统计系统给出结论的样本 -->
        <ul class="legend">
          <li>
            <span class="sw r-curve" />级联系统
            <span class="muted">纵轴口径：只统计系统给出结论的样本，拒识样本不计入</span>
          </li>
          <li v-for="r in refs" :key="r.key">
            <span class="sw" :class="r.cls" />{{ r.zh }}
            <b class="num">{{ r.value.toFixed(4) }}</b>
            <span class="muted">{{ r.hint }}</span>
          </li>
        </ul>
      </div>

      <dl class="readout">
        <div v-for="item in readout" :key="item.zh">
          <dt>{{ item.zh }}</dt>
          <dd class="num">{{ item.v }}</dd>
        </div>
      </dl>
    </figcaption>

    <svg :viewBox="`0 0 ${W} 272`" role="img"
         aria-label="横轴是 BERT 调用率，纵轴是已判定样本的系统准确率。曲线随 BERT 调用率上升，在约 4.5% 的调用率处追平 BERT 单模型的 85.88%。">
      <!-- 截断轴的刻度值必须保留，否则会误读斜率 -->
      <g class="grid">
        <line v-for="t in yTicks" :key="t" :x1="X0" :x2="X1" :y1="yOf(t)" :y2="yOf(t)" />
      </g>
      <g class="tick">
        <text v-for="t in yTicks" :key="t" :x="X0 - 8" :y="yOf(t) + 4">{{ t.toFixed(2) }}</text>
      </g>

      <!-- 两个参照系 -->
      <g class="ref">
        <line v-for="r in refs" :key="r.key" :class="r.cls"
              :x1="X0" :x2="X1" :y1="r.y" :y2="r.y" />
      </g>

      <!-- 当前点在横轴上的落点 -->
      <line class="drop" :x1="activeXY.x" :x2="activeXY.x" :y1="activeXY.y" :y2="Y1" />

      <!-- 主曲线：每个点都是真实跑一遍级联的结果 -->
      <polyline class="curve" :points="curve" />

      <g class="dots">
        <circle v-for="d in dots" :key="d.key" :cx="d.cx" :cy="d.cy" r="2.6" />
      </g>

      <!-- 追平点 -->
      <template v-if="crossing">
        <circle class="cross-mark" :cx="crossing.x" :cy="crossing.y" r="5.5" />
        <!-- 标注保持短，避免压到左侧刻度；口径说明交给图例与读数区 -->
        <text class="cross-lbl" :x="crossing.x - 10" :y="crossing.y - 9">追平 BERT 单模型</text>
      </template>

      <!-- 当前点 -->
      <circle class="active" :cx="activeXY.x" :cy="activeXY.y" r="6" />

      <line class="axis-line" :x1="X0" :x2="X1" :y1="Y1" :y2="Y1" />

      <!-- 拒识率：独立量纲，只标最高值当标尺 -->
      <path class="reject-area" :d="rejectArea" />
      <line class="axis-line" :x1="X0" :x2="X1" :y1="RB1" :y2="RB1" />
      <text class="ribbon-lbl" :x="X0" :y="RB0 - 6">拒识率</text>
      <text class="ribbon-max" :x="X1" :y="RB0 - 6">
        {{ (scale.rejectMax * 100).toFixed(1) }}%
      </text>

      <g class="tick">
        <template v-for="t in xTicks" :key="t">
          <line :x1="xOf(t)" :x2="xOf(t)" :y1="RB1" :y2="RB1 + 5" />
          <text class="mid" :x="xOf(t)" :y="TICK_Y">{{ (t * 100).toFixed(0) }}%</text>
        </template>
      </g>

      <g class="hit">
        <rect v-for="h in hits" :key="h.key" :x="h.x" :y="Y0" :width="h.w"
              :height="RB1 - Y0"><title>{{ h.title }}</title></rect>
      </g>
    </svg>

    <!-- 滑块只扫升级线，拒识线固定；两个都动会成为难以操作的二维曲面 -->
    <div class="slider">
      <input type="range" min="0" :max="points.length - 1" step="1" :value="modelValue"
             aria-label="升级线" @input="emit('update:modelValue', Number($event.target.value))" />
      <div class="ends">
        <span class="num">{{ points[0].escalate_at.toFixed(2) }}</span>
        <span v-if="rejectBelow !== null">升级线 · 拒识线固定 {{ rejectBelow.toFixed(2) }}</span>
        <span class="num">{{ points[points.length - 1].escalate_at.toFixed(2) }}</span>
      </div>
    </div>
  </figure>
</template>

<style scoped>
.fig {
  margin: 0;
}

.head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 20px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

h3 {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 15px;
  font-weight: 700;
}

.legend {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 6px 0 0;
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

.legend b {
  color: var(--ink);
  font-weight: 600;
}

.sw {
  display: block;
  flex: none;
  width: 16px;
  height: 0;
  border-top-width: 2px;
}

/* 主曲线实线 + 数据色：蓝 = 数据，灰 = 参照 */
.sw.r-curve {
  border-top-style: solid;
  border-top-color: var(--blue-3);
}

.sw.r-teacher {
  border-top-style: dashed;
  border-top-color: var(--muted);
}

.sw.r-oracle {
  border-top-style: dotted;
  border-top-color: var(--muted);
}

.readout {
  display: flex;
  gap: 20px;
  margin: 0;
}

.readout dt {
  font-size: 11px;
  color: var(--muted);
}

.readout dd {
  margin: 2px 0 0;
  font-size: 17px;
  font-weight: 600;
  color: var(--accent-deep);
}

.chip {
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 400;
  line-height: 1;
  padding: 3px 5px;
  border-radius: 3px;
  color: var(--surface);
  background: var(--accent-deep);
}

svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

.grid line {
  stroke: var(--rule);
  stroke-width: 1;
}

.axis-line {
  stroke: var(--rule-strong);
  stroke-width: 1;
}

/* 两条参照线统一用 --muted，靠虚实区分：--rule-strong 在暗色主题下对比度不足 */
.r-teacher {
  stroke: var(--muted);
  stroke-width: 1.5;
  stroke-dasharray: 6 3;
}

.r-oracle {
  stroke: var(--muted);
  stroke-width: 1.5;
  stroke-dasharray: 1.5 3;
}

.curve {
  fill: none;
  stroke: var(--blue-3);
  stroke-width: 2.5;
  stroke-linejoin: round;
  stroke-linecap: round;
}

.dots circle {
  fill: var(--blue-3);
}

.drop {
  stroke: var(--blue-4);
  stroke-width: 1;
  stroke-dasharray: 3 3;
}

/* 当前点：实心 + 一圈底色描边，压在曲线上也看得清 */
.active {
  fill: var(--blue-4);
  stroke: var(--surface);
  stroke-width: 2;
}

.cross-mark {
  fill: var(--surface);
  stroke: var(--muted);
  stroke-width: 2;
}

.cross-lbl {
  fill: var(--ink-2);
  font-size: 11px;
  font-family: var(--mono);
  text-anchor: end;
}

.reject-area {
  fill: var(--blue-1);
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
  text-anchor: end;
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

.hit rect {
  fill: transparent;
}

.slider {
  margin-top: 14px;
}

input[type='range'] {
  -webkit-appearance: none;
  appearance: none;
  display: block;
  width: 100%;
  height: 20px;
  margin: 0;
  background: transparent;
  cursor: pointer;
}

input[type='range']::-webkit-slider-runnable-track {
  height: 4px;
  border-radius: 2px;
  background: var(--rule);
}

input[type='range']::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 18px;
  height: 18px;
  margin-top: -7px;
  border-radius: 50%;
  background: var(--accent);
  border: 2px solid var(--panel);
  box-shadow: 0 0 0 1px var(--rule-strong);
}

input[type='range']::-moz-range-track {
  height: 4px;
  border-radius: 2px;
  background: var(--rule);
}

input[type='range']::-moz-range-thumb {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--accent);
  border: 2px solid var(--panel);
}

.ends {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 11px;
  color: var(--muted);
  margin-top: 2px;
}
</style>
