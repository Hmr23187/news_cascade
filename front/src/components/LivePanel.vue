<script setup>
/* ============================================================================
   首屏右侧「实时预览」紧凑版：开屏时用示例标题请求一次真实结果（非演示动画），
   用户提交后换成用户自己的。

   不直接嵌 ResultPanel（完整版）：右栏宽 450px 放不下决策链、置信标尺、
   候选列表、元信息四段，完整版在用户提交后铺在下方。
   ========================================================================= */
import { computed } from 'vue'
import { DECISIONS, decidingModel, levelsUsed, modelName, toPercent, triggerText }
  from '../lib/decision.js'
import { labelName } from '../lib/labels.js'

const props = defineProps({
  result: { type: Object, default: null },
  loading: { type: Boolean, default: false },
  /** true = 这是开屏预取的示例，不是用户提交的。只影响标题文案 */
  example: { type: Boolean, default: false },
})

const decision = computed(() => DECISIONS[props.result?.decision] ?? null)
const top = computed(() => props.result?.labels?.[0] ?? null)
const pct = computed(() => toPercent(top.value?.prob))

/** 拒识样本后端故意不给二级类（没采信就没有「细分是哪个」） */
const sub = computed(() => {
  if (props.result?.decision === 'rejected') return null
  const s = props.result?.sub_labels?.[0]?.label
  return s ? { slug: s, name: labelName(s) } : null
})

/** 一句话说清「为什么是它、走了几级」 */
const path = computed(() => {
  if (!props.result) return ''
  const t = triggerText(props.result?.rule?.trigger)
  const n = levelsUsed(props.result)
  const who = props.result.decision === 'rejected'
    ? '转人工'
    : modelName(decidingModel(props.result))
  const head = n ? `经过 ${n} 级 · 由 ${who} 判定` : `由 ${who} 判定`
  return t ? `${t}，${head}` : head
})
</script>

<template>
  <aside class="live" :class="{ busy: loading }" aria-live="polite">
    <div class="head">
      <span class="eyebrow">{{ example ? '实时预览 · 示例' : '识别结果' }}</span>
      <span v-if="decision" class="badge" :class="`b-${result.decision}`">
        {{ decision.zh }}
      </span>
      <span v-else-if="loading" class="badge b-wait">识别中</span>
    </div>

    <template v-if="result">
      <p class="text">{{ result.text }}</p>

      <div class="row">
        <span class="k">命中频道</span>
        <span class="v">
          <strong>{{ labelName(top?.label) }}</strong>
          <em class="slug num">{{ top?.label }}</em>
        </span>
      </div>

      <div class="row">
        <span class="k">置信度</span>
        <span class="v num">{{ pct.toFixed(1) }}%</span>
      </div>
      <div class="bar"><span :style="{ width: pct + '%' }" /></div>

      <div v-if="sub" class="row">
        <span class="k">二级类</span>
        <span class="v">{{ sub.name }}</span>
      </div>

      <div class="row foot">
        <span class="k">决策路径</span>
        <span class="v small">{{ path }}</span>
      </div>
    </template>

    <template v-else>
      <p class="placeholder">
        {{ loading ? '请求中…' : '未连接到后端，暂时无法显示结果。' }}
      </p>
    </template>
  </aside>
</template>

<style scoped>
/* 不用阴影，深度由「底色差 + 边框」承担：--panel 压在 --surface 上，
   再加一圈 --rule；暗色主题下也不会糊成一团黑。 */
.live {
  background: var(--panel);
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  padding: 20px;
  transition: opacity 0.15s ease;
}

.live.busy {
  opacity: 0.62;
}

.head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}

.badge {
  font-size: 11.5px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  white-space: nowrap;
}

.b-accept {
  background: var(--success);
  color: #fff;
}

.b-escalated {
  background: var(--warn-wash);
  color: var(--warn);
  border: 1px solid color-mix(in srgb, var(--warn) 40%, transparent);
}

.b-rejected {
  background: var(--reject-wash);
  color: var(--reject);
  border: 1px dashed var(--rule-strong);
}

.b-wait {
  background: var(--code-bg);
  color: var(--muted);
  border: 1px solid var(--rule);
}

.text {
  font-size: 14.5px;
  font-weight: 600;
  line-height: 1.55;
  margin-bottom: 14px;
}

.row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  font-size: 13px;
  padding: 5px 0;
}

.k {
  color: var(--muted);
  flex-shrink: 0;
}

.v {
  color: var(--ink);
  text-align: right;
  min-width: 0;
}

.v .slug {
  font-size: 11px;
  color: var(--muted);
  margin-left: 5px;
}

.v.small {
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--ink-2);
}

.bar {
  height: 6px;
  background: var(--code-bg);
  border-radius: 3px;
  overflow: hidden;
  margin: 2px 0 8px;
}

.bar span {
  display: block;
  height: 100%;
  border-radius: 3px;
  background: linear-gradient(90deg, var(--accent), var(--accent-deep));
  transition: width 0.35s ease;
}

.foot {
  border-top: 1px solid var(--rule);
  margin-top: 8px;
  padding-top: 11px;
  align-items: flex-start;
}

.placeholder {
  font-size: 13px;
  color: var(--muted);
  line-height: 1.7;
}

@media (prefers-reduced-motion: reduce) {
  .bar span {
    transition: none;
  }
}
</style>
