<script setup>
import { computed } from 'vue'
import { labelName } from '../lib/labels.js'
import { toPercent } from '../lib/decision.js'

const props = defineProps({
  result: { type: Object, required: true },
})

// 不给兜底值：拿不到拒识线就一组都不分，避免按虚构阈值分组
const rejectLine = computed(() => toPercent(props.result?.rule?.reject_below))
const hasLine = computed(() =>
  Number.isFinite(Number(props.result?.rule?.reject_below)))

const rows = computed(() =>
  (props.result?.labels ?? []).map((l, i) => ({
    rank: i + 1,
    slug: l.label,
    name: labelName(l.label),
    prob: Number(l.prob) || 0,
    pct: toPercent(l.prob),
    strong: i === 0,
  })),
)

/** 候选按后端拒识阈值分两组。多标签下 2、3 名可能同样正确，故不按名次分主次 */
const possible = computed(() =>
  hasLine.value ? rows.value.filter((r) => r.pct >= rejectLine.value) : rows.value)
const excluded = computed(() =>
  hasLine.value ? rows.value.filter((r) => r.pct < rejectLine.value) : [])
</script>

<template>
  <section class="cands">
    <div class="head">
      <span class="eyebrow">候选标签</span>
      <span class="dim count">
        共 {{ rows.length }} 个 · 本任务为<span class="em">多标签</span>分类，
        输出为候选集合，而非单一答案
      </span>
    </div>

    <!-- 系统认为可能的 -->
    <ul class="list">
      <li v-for="r in possible" :key="r.slug" class="row">
        <span class="dot" />
        <span class="bar-cell">
          <span class="bar" :class="{ strong: r.strong }" :style="{ width: r.pct + '%' }" />
          <!-- 拒识线：画在概率轴上，低于它的候选会自然够不到 -->
          <span v-if="hasLine" class="line" :style="{ left: rejectLine + '%' }" />
        </span>
        <span class="name" :class="{ strong: r.strong }">{{ r.name }}</span>
        <span class="slug num">{{ r.slug }}</span>
        <span class="pct num">{{ r.pct.toFixed(1) }}</span>
      </li>
    </ul>

    <!-- 低于拒识线的：单独一组，别和候选混在一起 -->
    <template v-if="excluded.length">
      <p class="eyebrow sub">低于拒识线 · {{ rejectLine.toFixed(0) }}</p>
      <ul class="list">
        <li v-for="r in excluded" :key="r.slug" class="row faded">
          <span class="dot hollow" />
          <span class="bar-cell">
            <span class="bar" :style="{ width: r.pct + '%' }" />
            <span class="line" :style="{ left: rejectLine + '%' }" />
          </span>
          <span class="name">{{ r.name }}</span>
          <span class="slug num">{{ r.slug }}</span>
          <span class="pct num">{{ r.pct.toFixed(1) }}</span>
        </li>
      </ul>
    </template>
  </section>
</template>

<style scoped>
.head {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
}

.count {
  font-size: 12.5px;
}

.em {
  color: var(--ink);
}

.sub {
  margin-top: 16px;
}

.list {
  list-style: none;
  margin: 12px 0 0;
  padding: 0;
  display: grid;
  gap: 7px;
}

.row {
  display: grid;
  grid-template-columns: 9px minmax(60px, 1fr) minmax(0, 15rem) minmax(0, 13rem) 3.6rem;
  align-items: center;
  gap: 12px;
}

.row.faded {
  opacity: 0.62;
}

.dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  border: 1px solid var(--accent);
  background: var(--accent);
}

.dot.hollow {
  background: transparent;
  border-color: var(--rule-strong);
}

.bar-cell {
  position: relative;
  height: 4px;
  background: var(--code-bg);
  border-radius: 2px;
}

.bar {
  display: block;
  height: 100%;
  border-radius: 2px;
  background: var(--blue-1);
  transition: width 0.4s cubic-bezier(0.22, 1, 0.36, 1);
}

.bar.strong {
  background: var(--blue-3);
}

/* 拒识线用虚线，与图表里的阈值线保持一致 */
.line {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 0;
  border-left: 1px dashed var(--rule-strong);
}

.name {
  font-size: 14px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.name.strong {
  font-weight: 600;
}

.slug {
  font-size: 11px;
  color: var(--muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pct {
  text-align: right;
  font-size: 13px;
  color: var(--ink-2);
}

/* 窄屏只留「圆点 + 概率条 + 名字」。slug 和百分比是辅助信息，
   挤在一起反而看不清，让位给名字 */
@media (max-width: 760px) {
  .row {
    grid-template-columns: 9px minmax(40px, 1fr) minmax(0, auto);
  }
  .slug,
  .pct {
    display: none;
  }
}
</style>
