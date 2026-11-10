<script setup>
import { computed } from 'vue'
import { buildStages, l1PairName, modelName, triggerText } from '../lib/decision.js'
import { labelName } from '../lib/labels.js'

const props = defineProps({
  result: { type: Object, required: true },
})

const stages = computed(() => buildStages(props.result))
const trigger = computed(() => triggerText(props.result?.rule?.trigger))

/** 该级每个模型自己的结论 —— 不做任何合并，分歧要能一眼看出来 */
function outputsOf(stage) {
  return (stage.outputs ?? []).map((o) => ({
    model: o.model,
    name: modelName(o.model),
    top: o.labels?.[0] ?? null,
  }))
}

function markOf(stage) {
  if (stage.state === 'decided') return '采信'
  if (stage.state === 'passed') return '升级 →'
  if (stage.state === 'rejected') return '转人工'
  return '未进入'
}

/** 两模型是否给出了不同答案 */
function disagree(stage) {
  const outs = stage.outputs ?? []
  if (outs.length < 2) return false
  const [a, b] = outs.map((o) => o.labels?.[0]?.label)
  return a !== b
}

/** 第一级两模型的展示名，与置信度刻度共用 lib/decision.js 的 l1PairName */
const l1Pair = computed(() => l1PairName(props.result))
</script>

<template>
  <section class="trace">
    <div class="head">
      <span class="eyebrow">决策轨迹</span>
      <span v-if="trigger" class="trigger dim">{{ trigger }}</span>
    </div>

    <ol class="stages">
      <li
        v-for="(stage, i) in stages"
        :key="stage.key"
        class="stage"
        :class="[`is-${stage.state}`, { ran: stage.ran }]"
      >
        <!-- 级与级之间的流向。没走到的级之间不画，避免读成"也走了" -->
        <span v-if="i > 0" class="link" :class="{ on: stage.ran }" aria-hidden="true" />

        <div class="card">
          <div class="top">
            <span class="name">{{ stage.name }}</span>
            <span class="mark">{{ markOf(stage) }}</span>
          </div>

          <!-- 跑过的级：列出各模型自己的结论 -->
          <ul v-if="stage.ran && outputsOf(stage).length" class="outs">
            <li v-for="o in outputsOf(stage)" :key="o.model" class="out">
              <span class="m muted">{{ o.name }}</span>
              <span class="arrow muted" aria-hidden="true">→</span>
              <span class="lab">{{ labelName(o.top?.label) }}</span>
              <span v-if="o.top" class="p num muted">{{ o.top.prob.toFixed(2) }}</span>
            </li>
          </ul>

          <!-- 拒识出口没有 outputs，这里说明落到该出口的原因（状态徽标已写「转人工」） -->
          <p v-else-if="stage.state === 'rejected'" class="none muted">
            三级模型均未给出可信结论，该样本不自动处理
          </p>
          <p v-else-if="!stage.ran" class="none muted">该样本未进入此级</p>

          <!-- 第一级的分歧是整条路径的起点，单独点出来 -->
          <p v-if="stage.key === 'l1' && disagree(stage)" class="verdict">
            <span class="x" aria-hidden="true">✕</span> {{ l1Pair }} 结论不一致，触发升级
          </p>
          <p v-else-if="stage.key === 'l1' && stage.state === 'decided'" class="verdict ok">
            <span aria-hidden="true">✓</span> {{ l1Pair }} 结论一致
          </p>
        </div>
      </li>
    </ol>
  </section>
</template>

<style scoped>
.head {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
}

.trigger {
  font-size: 13px;
}

.stages {
  list-style: none;
  margin: 14px 0 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
}

.stage {
  position: relative;
  min-width: 0;
}

/* 连接线：只在"这一级真的跑过"时点亮，否则留灰 */
.link {
  position: absolute;
  left: -9px;
  top: 17px;
  width: 8px;
  height: 1px;
  background: var(--rule-strong);
}

.link.on {
  background: var(--accent);
}

.card {
  height: 100%;
  border: 1px solid var(--rule);
  border-radius: var(--radius-sm);
  padding: 11px 12px 12px;
  background: transparent;
}

/* 走过了但没定下来：动过，付出了代价 */
.is-passed .card {
  border-color: var(--accent);
  background: var(--accent-wash);
}

/* 在这拍板：实心边框，最实 */
.is-decided .card {
  border-color: var(--accent);
  background: var(--panel);
}

/* 拒识出口：虚线 + 灰。它是流程的终点，不是错误 */
.is-rejected .card {
  border-style: dashed;
  border-color: var(--rule-strong);
  background: var(--panel);
}

.is-skipped .card {
  border-style: dashed;
}

.top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.name {
  font-size: 13px;
  font-weight: 600;
}

.is-skipped .name {
  color: var(--muted);
  font-weight: 400;
}

.mark {
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: 0.04em;
  padding: 1px 6px;
  border-radius: 999px;
  color: var(--muted);
  background: var(--code-bg);
  white-space: nowrap;
}

.is-decided .mark {
  background: var(--accent);
  color: #fff;
}

.is-passed .mark {
  background: var(--accent);
  color: #fff;
}

.is-rejected .mark {
  background: var(--rule);
}

.outs {
  list-style: none;
  margin: 9px 0 0;
  padding: 0;
  display: grid;
  gap: 3px;
}

.out {
  display: flex;
  align-items: baseline;
  gap: 5px;
  font-size: 11.5px;
  min-width: 0;
}

.m {
  font-family: var(--mono);
  font-size: 10.5px;
  flex-shrink: 0;
}

.lab {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink);
}

.p {
  margin-left: auto;
  font-size: 10.5px;
  flex-shrink: 0;
}

.none {
  font-size: 11.5px;
  margin-top: 9px;
}

.verdict {
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--rule);
  font-size: 11.5px;
  line-height: 1.5;
  color: var(--ink-2);
}

.verdict .x {
  color: var(--accent-deep);
  font-weight: 700;
}

.verdict.ok {
  color: var(--muted);
}

@media (max-width: 760px) {
  .stages {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .link {
    display: none;
  }
}
</style>
