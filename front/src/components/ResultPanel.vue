<script setup>
import { computed } from 'vue'
import DecisionTrace from './DecisionTrace.vue'
import ConfidenceScale from './ConfidenceScale.vue'
import CandidateList from './CandidateList.vue'
import { labelName } from '../lib/labels.js'
import { DECISIONS, decidedStage, decidingModel, levelsUsed, modelName, triggerText } from '../lib/decision.js'

const props = defineProps({
  result: { type: Object, required: true },
})

const decision = computed(() => DECISIONS[props.result?.decision] ?? null)
const decided = computed(() => decidedStage(props.result))
const levels = computed(() => levelsUsed(props.result))

/**
 * 一句话总结：候选数、判定模型、触发原因、经过级数。
 */
const summary = computed(() => {
  const n = props.result?.labels?.length ?? 0
  const parts = []

  parts.push(n ? `候选 ${n} 个` : '无候选')

  if (decided.value && decided.value.key !== 'reject') {
    // 只写模型名，不重复层级；层级由「经过级数」和决策轨迹交代
    const who = (decided.value.outputs ?? [])[0]?.model
    parts.push(`由 ${modelName(who)} 判定`)
  }

  const t = triggerText(props.result?.rule?.trigger)
  if (t) parts.push(t)

  // 拒识是「三级走满、无人采信」，不能写成「经过 3 级」以免读反
  parts.push(
    props.result?.decision === 'rejected'
      ? `三级走满，转人工复核`
      : `经过 ${levels.value} 级`,
  )

  return parts.join(' · ')
})

const consistent = computed(() => props.result?.consistent)
const isPlaceholder = computed(() => props.result?.source === 'placeholder')

/**
 * 二级类（层，不是级）的 Top-1，作为「层级一致」的参照物。
 * 只取第一个不铺开；不显示概率：fastText 概率被截到 1.0，无参考价值。
 */
const sub = computed(() => {
  const top = props.result?.sub_labels?.[0]
  if (!top?.label) return null
  return { slug: top.label, name: labelName(top.label) }
})

/** 拒识没有判定模型 —— 它没被采信，是转人工的 */
const decider = computed(() =>
  props.result?.decision === 'rejected' ? '转人工' : modelName(decidingModel(props.result)),
)
</script>

<template>
  <article class="result fade-in">
    <div class="head">
      <span class="eyebrow">识别结果</span>
      <span class="badge" :class="`b-${result.decision}`">
        {{ decision?.zh ?? result.decision }}
        <span class="en">{{ decision?.en ?? '' }}</span>
      </span>
    </div>

    <p class="summary">{{ summary }}</p>

    <hr class="hr" />

    <DecisionTrace :result="result" />

    <hr class="hr" />

    <ConfidenceScale :result="result" />

    <hr class="hr" />

    <CandidateList :result="result" />

    <hr class="hr" />

    <!-- 元信息：一行放得下的放这里，放不下的才对 -->
    <dl class="meta">
      <div>
        <dt class="eyebrow">判定模型</dt>
        <dd>{{ decider }}</dd>
      </div>
      <!-- 二级类排在「层级一致」前：✓/✕ 描述两个预测的关系，需要左边作参照 -->
      <!-- 拒识样本不显示此格：后端不提供二级类，避免与「判了但没结果」混淆 -->
      <div v-if="result.decision !== 'rejected'">
        <dt class="eyebrow">二级类</dt>
        <dd v-if="sub">
          {{ sub.name }} <span class="slug num">{{ sub.slug }}</span>
        </dd>
        <dd v-else class="dim">— 未判定</dd>
      </div>
      <div>
        <dt class="eyebrow">层级一致</dt>
        <dd :class="{ bad: consistent === false }">
          <template v-if="consistent === true">✓ 一致</template>
          <template v-else-if="consistent === false">✕ 不一致</template>
          <!-- null = 后端未给出判断（占位模式或暂无 L2 预测），不臆断为一致/不一致 -->
          <template v-else>— 无层级信息</template>
        </dd>
      </div>
      <div>
        <dt class="eyebrow">经过级数</dt>
        <dd class="num">{{ levels }}</dd>
      </div>
    </dl>

    <!-- 后端给的说明。占位模式下这条就是「这是假数据」的凭证 -->
    <p v-if="result.message" class="notice" :class="{ warn: isPlaceholder }">
      {{ result.message }}
    </p>

    <blockquote class="quote">{{ result.text }}</blockquote>
  </article>
</template>

<style scoped>
/* 同 LivePanel：不用阴影，靠底色差 + 边框 */
.result {
  margin-top: 34px;
  padding: 28px;
  background: var(--panel);
  border: 1px solid var(--rule);
  border-radius: var(--radius);
}

.head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

/* 三个决策状态用语义色，一眼可读 */
.badge {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  padding: 4px 12px;
  border-radius: 999px;
  border: 1px solid transparent;
  white-space: nowrap;
}

.badge .en {
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: 0.06em;
  opacity: 0.75;
  font-weight: 400;
}

.b-accept {
  background: var(--success);
  border-color: var(--success);
  color: #fff;
}

.b-escalated {
  background: var(--warn-wash);
  border-color: color-mix(in srgb, var(--warn) 50%, transparent);
  color: var(--warn);
}

.b-rejected {
  background: var(--reject-wash);
  border-color: var(--rule-strong);
  border-style: dashed;
  color: var(--reject);
}

.summary {
  margin-top: 14px;
  font-size: 18px;
  font-weight: 700;
  line-height: 1.55;
  letter-spacing: -0.01em;
  text-wrap: balance;
}

.result > .hr {
  margin: 22px 0 18px;
}

.meta {
  display: flex;
  gap: 40px;
  flex-wrap: wrap;
  margin: 0;
}

.meta dt {
  margin-bottom: 3px;
}

.meta dd {
  margin: 0;
  font-size: 14px;
}

.meta dd.bad {
  color: var(--danger);
  font-weight: 600;
}

.meta dd .slug {
  font-size: 11px;
  color: var(--muted);
}

.notice {
  margin-top: 18px;
  font-size: 12.5px;
  line-height: 1.7;
  color: var(--ink-2);
  border-left: 3px solid var(--rule-strong);
  background: var(--code-bg);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  padding: 8px 14px;
}

.notice.warn {
  border-left-color: var(--warn);
  background: var(--warn-wash);
}

.quote {
  margin: 22px 0 0;
  padding: 0 0 0 16px;
  border-left: 1px solid var(--rule-strong);
  font-size: 14px;
  line-height: 1.8;
  color: var(--ink-2);
}
</style>
