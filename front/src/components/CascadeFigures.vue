<script setup>
/* ============================================================================
   级联成本与覆盖证据图组

   数据来自离线导出的 front/src/data/analytics.json（全量验证集统计，非接口），
   自带 meta.artifacts 记录各模型产物的路径与时间。
   升级线滑块为三图共用：各图数值统一取自同一网格点 points[i]，保证口径一致。
   ========================================================================= */
import { computed, ref } from 'vue'
import analytics from '../data/analytics.json'
import CalibrationChart from './CalibrationChart.vue'
import RiskCoverageChart from './RiskCoverageChart.vue'
import FlowChart from './FlowChart.vue'
import L2ConsistencyChart from './L2ConsistencyChart.vue'
import { savingRatio } from '../lib/cost.js'

const meta = analytics.meta
const rc = analytics.risk_coverage
const points = rc.points

/** 滑块初始停在线上生效的升级线位置，找不到则退回第一个点 */
const at = points.findIndex(
  (p) => Math.abs(p.escalate_at - meta.thresholds.escalate_at) < 1e-9)
const idx = ref(at < 0 ? 0 : at)
const active = computed(() => points[idx.value])

/** 标题数值固定取线上点，不随滑块变化：标题是结论，读数在第二张图 */
const online = computed(() => points[at < 0 ? 0 : at])

/* 标题统一报算力节省而非调用率（两者是不同的量），调用率放副标题；
   算法见 lib/cost.js，两页共用一处 */
const saved = computed(() => savingRatio(online.value.teacher_traffic, online.value.segments[1].share))
</script>

<template>
  <section class="figures">
    <header class="head">
      <p class="eyebrow">验证集 {{ meta.n.toLocaleString() }} 条 · 三级级联实测</p>
      <h2>
        算力节省
        <span class="num-lg">{{ (saved * 100).toFixed(0) }}%</span>
      </h2>
      <p class="sub">
        相对 BERT 单跑。BERT 实际只承担了
        {{ (online.teacher_traffic * 100).toFixed(1) }}% 的样本，
        其余由 fastText、TextCNN 和 RBT3 处理。
      </p>
    </header>

    <CalibrationChart :cal="analytics.calibration"
                      :escalate-at="meta.thresholds.escalate_at" />

    <hr class="hr" />

    <RiskCoverageChart v-model="idx" :points="points" :reference="rc.reference"
                       :online-at="meta.thresholds.escalate_at"
                       :reject-below="rc.fixed.reject_below" />

    <hr class="hr" />

    <FlowChart :segments="active.segments"
               :teacher-traffic="active.teacher_traffic" />

    <!-- 这张不属于级联，样本量不同；口径从成本切换为二级类并行头的必要性，分隔线即口径切换 -->
    <hr class="hr" />

    <L2ConsistencyChart />
  </section>
</template>

<style scoped>
.figures {
  display: grid;
  gap: 26px;
  margin-top: 8px;
  padding-top: 44px;
}

.head {
  margin-bottom: 4px;
}

h2 {
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 10px;
  font-size: clamp(20px, 3vw, 26px);
}

.num-lg {
  color: var(--accent-deep);
}

.sub {
  margin-top: 8px;
  max-width: 62ch;
  font-size: 14px;
  line-height: 1.8;
  color: var(--ink-2);
}

@media (max-width: 640px) {
  .figures {
    padding-top: 32px;
  }
}
</style>
