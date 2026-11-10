<script setup>
/* ============================================================================
   技术指标 —— 面向技术评审

   保留完整图注、口径与样本量，这些限定条件是该页数字成立的前提。
   四张图均来自离线导出的 front/src/data/analytics.json（scripts/export_analytics.py），
   与实时请求无关；四图共用升级线滑块，最后一张二级类图口径与样本量不同。
   ========================================================================= */
import CascadeFigures from '../components/CascadeFigures.vue'
import analytics from '../data/analytics.json'
</script>

<template>
  <section class="head">
    <p class="eyebrow">技术指标</p>
    <h1>离线实验评估结果</h1>
    <p class="note">
      下述为<strong>离线评估</strong>结果，供技术参考，<strong>不等于线上实时表现</strong>。
      数据来自验证集全量跑批（{{ analytics.meta.n.toLocaleString() }} 条），
      由 <code>scripts/export_analytics.py</code> 导出，非接口返回。
    </p>
  </section>

  <CascadeFigures />
</template>

<style scoped>
.head {
  padding: 46px 0 4px;
}

.eyebrow {
  font-family: var(--mono);
  font-size: 12px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 600;
}

h1 {
  margin-top: 12px;
  font-size: clamp(24px, 3.4vw, 32px);
  font-weight: 700;
  letter-spacing: -0.02em;
}

.note {
  margin-top: 14px;
  max-width: 68ch;
  font-size: 14px;
  line-height: 1.8;
  color: var(--ink-2);
  border-left: 3px solid var(--rule-strong);
  padding-left: 16px;
}

.note strong {
  color: var(--ink);
  font-weight: 600;
}

code {
  font-family: var(--mono);
  font-size: 0.9em;
  background: var(--code-bg);
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 1px 5px;
}
</style>
