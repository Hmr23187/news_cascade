<script setup>
/* ============================================================================
   二级类一致性的增益 —— 一致 / 矛盾两组的一级类准确率对比。

   若「层级一致」是免费的风险信号（不占级联任何一级，只多跑一次 fastText），
   矛盾组的一级类准确率应明显更低。自变量只有两个离散取值，故用横条而非曲线。

   样本口径只用两个模型都未训练过的样本（clean_n），避免 L2 背答案抬高一致组；
   图注必须带此样本量。「判不了」档（约万分之三）不画，由注脚交代。
   ========================================================================= */
import { computed } from 'vue'
import l2 from '../data/l2.json'

const meta = l2.meta
/** 只画判得出来的两组。unknown 单独剔除，理由见文件头 */
const rows = computed(() => l2.groups.filter((g) => g.key !== 'unknown'))

/** 两组准确率差值，即本图结论，展示在标题上 */
const gap = computed(() => {
  const [a, b] = rows.value
  return (a.l1_acc - b.l1_acc) * 100
})

const W = 860
const X0 = 176          // 条形起点：左边留给组名和样本量
const X1 = 764          // 条形终点 = 100%
const VALUE_X = 858     // 数值右对齐的固定列，不跟着条长跑
const ROW_H = 26
const ROW_Y = [30, 76]  // 两根条的 y
const AXIS_Y = 118

const xOf = (v) => X0 + v * (X1 - X0)
const ticks = [0, 0.25, 0.5, 0.75, 1]
</script>

<template>
  <figure class="fig">
    <figcaption class="head">
      <div class="left">
        <h3>二级类一致性的增益</h3>
        <!-- 按任务称「一级类 / 二级类」，不点名模型：两级同为 fastText，
             点名无法区分；这里比的也不是级联第二级的 RBT3。 -->
        <p class="sub">
          一级类与二级类模型均未参与训练的 {{ meta.clean_n.toLocaleString() }} 条样本上
        </p>
      </div>
      <div class="claim">
        <span class="num-lg">{{ gap.toFixed(1) }}</span>
        <span class="unit">个点</span>
      </div>
    </figcaption>

    <svg :viewBox="`0 0 ${W} 140`" role="img"
         aria-label="一致组的一级类准确率 72.1%，矛盾组 53.8%，相差 18.4 个百分点。">
      <!-- 网格。0/25/50/75/100 五档，和条形同一个比例尺 -->
      <g class="grid">
        <line v-for="t in ticks" :key="t" :x1="xOf(t)" :x2="xOf(t)"
              :y1="ROW_Y[0] - 8" :y2="AXIS_Y" />
      </g>

      <g v-for="(g, i) in rows" :key="g.key">
        <!-- 组名 + 样本量：两组样本数不同，标出才可判断可信度 -->
        <text class="lbl" :x="0" :y="ROW_Y[i] + 13">{{ g.zh }}</text>
        <text class="sub-lbl num" :x="0" :y="ROW_Y[i] + 28">
          {{ g.n.toLocaleString() }} 条
        </text>

        <!-- 条底：把 100% 的范围画出来，否则「72%」看不出还剩多少 -->
        <rect class="track" :x="X0" :y="ROW_Y[i]" :width="X1 - X0" :height="ROW_H" rx="4" />
        <rect class="bar" :class="`b-${g.key}`" :x="X0" :y="ROW_Y[i]"
              :width="xOf(g.l1_acc) - X0" :height="ROW_H" rx="4" />

        <!-- 数值用文字色：颜色只区分身份，读数由条形长度承担 -->
        <text class="val num" :x="VALUE_X" :y="ROW_Y[i] + 18">
          {{ (g.l1_acc * 100).toFixed(1) }}%
        </text>
      </g>

      <g class="tick">
        <template v-for="t in ticks" :key="t">
          <line :x1="xOf(t)" :x2="xOf(t)" :y1="AXIS_Y" :y2="AXIS_Y + 5" />
          <text :x="xOf(t)" :y="AXIS_Y + 18">{{ (t * 100).toFixed(0) }}%</text>
        </template>
      </g>
      <text class="tick-cap" :x="X1 + 20" :y="AXIS_Y + 18">一级类准确率</text>
    </svg>

    <p class="foot">
      判为「矛盾」时一级类与二级类的预测相左，一级类准确率<strong>半数以上为错</strong>。
      该标志可用作升级判据，且不增加任何算力开销。
    </p>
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
  margin-bottom: 6px;
}

h3 {
  font-size: 15px;
  font-weight: 700;
}

.sub {
  margin-top: 4px;
  font-size: 12px;
  color: var(--muted);
}

/* 差值单独占一块，用最重的字重 —— 它是这张图的结论 */
.claim {
  display: flex;
  align-items: baseline;
  gap: 4px;
  color: var(--accent-deep);
}

.claim .unit {
  font-size: 12px;
  color: var(--muted);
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

.track {
  fill: var(--code-bg);
}

.bar {
  /* 2px 底色描边留缝，避免条与条底贴合处糊成一条边 */
  stroke: var(--surface);
  stroke-width: 2;
  paint-order: stroke;
}

/* 一致 / 矛盾用「可信 / 存疑」状态色，与识别结果徽章一致；
   颜色之外有组名兜底，不单靠颜色表意。 */
.b-agree {
  fill: var(--success);
}

.b-conflict {
  fill: var(--danger);
}

.lbl {
  fill: var(--ink);
  font-size: 14px;
  font-weight: 700;
}

.sub-lbl {
  fill: var(--muted);
  font-size: 11px;
}

.val {
  fill: var(--ink);
  font-size: 15px;
  font-weight: 700;
  text-anchor: end;
}

.tick text,
.tick-cap {
  fill: var(--muted);
  font-size: 11px;
  font-family: var(--mono);
}

.tick text {
  text-anchor: middle;
}

.tick-cap {
  font-family: var(--sans);
}

.tick line {
  stroke: var(--rule-strong);
  stroke-width: 1;
}

.foot {
  margin-top: 14px;
  font-size: 12.5px;
  line-height: 1.75;
  color: var(--ink-2);
}
</style>
