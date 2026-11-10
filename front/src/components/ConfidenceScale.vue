<script setup>
import { computed } from 'vue'
import { stageModels, toPercent } from '../lib/decision.js'

// 文案中的模型名从 lib/decision.js 的级定义取，不在本地重复维护
const l1Pair = stageModels('l1')
const l3Name = stageModels('l3')

const props = defineProps({
  result: { type: Object, required: true },
})

const value = computed(() => toPercent(props.result?.confidence))
// 阈值不给兜底值：后端不提供时不画决策线（模板按 null 判断），避免展示虚构阈值
const reject = computed(() => toPercent(props.result?.rule?.reject_below))
const escalate = computed(() => toPercent(props.result?.rule?.escalate_at))
// 判据用原始字段：toPercent 对缺失值返回 0，结果不能用于 null 判断
const hasRule = computed(() =>
  Number.isFinite(Number(props.result?.rule?.reject_below)) &&
  Number.isFinite(Number(props.result?.rule?.escalate_at)))

/** 后端是占位数据时置信度是编的，别把它当刻度用 */
const isPlaceholder = computed(() => props.result?.source === 'placeholder')

const fmt = (v) => `${v.toFixed(1)}%`
</script>

<template>
  <section class="scale">
    <div class="head">
      <span class="eyebrow">置信度刻度</span>
      <span class="muted note">
        两个阈值由后端 <code>stats</code> 下发，非前端写死
      </span>
    </div>

    <div class="track" :class="{ faint: isPlaceholder }">
      <!-- 三个区间：由两个阈值切出来。拿不到阈值就一个都不画（见 hasRule） -->
      <template v-if="hasRule">
        <span class="zone z-reject" :style="{ width: reject + '%' }" />
        <span
          class="zone z-escalate"
          :style="{ left: reject + '%', width: Math.max(0, escalate - reject) + '%' }"
        />
        <span
          class="zone z-accept"
          :style="{ left: escalate + '%', width: Math.max(0, 100 - escalate) + '%' }"
        />

        <!-- 阈值刻度线 -->
        <span class="tick" :style="{ left: reject + '%' }" />
        <span class="tick" :style="{ left: escalate + '%' }" />
      </template>

      <!-- 这条样本的落点。数值单独挂在针上方，见 .marker 的说明 -->
      <span class="marker" :style="{ left: value + '%' }">
        <span class="pin" />
        <span class="value num">{{ fmt(value) }}</span>
      </span>
    </div>

    <div v-if="hasRule" class="axis">
      <span class="lbl" :style="{ left: reject + '%' }">
        <span class="num">{{ fmt(reject) }}</span> 拒识线
      </span>
      <span class="lbl" :style="{ left: escalate + '%' }">
        <span class="num">{{ fmt(escalate) }}</span> 升级线
      </span>
    </div>

    <!-- 读法说明：徽标表示路径（是否进入更强模型），刻度表示置信度，二者不是同一件事 -->
    <p class="caption muted">
      <span class="em">「升级」指样本进入更强的模型，与「把握不足」不是同一件事</span>
      ——因此升级样本的置信度落点可以落在采信区：第二级可能很确定地判定了它。
      把样本推入下一级的主要判据是<span class="em">{{ l1Pair }} 的结论分歧</span>，
      置信度只是辅助信号。只有走到第三级的样本，该点才说明
      {{ l3Name }} 自身的置信度也只有这一水平。
    </p>

    <p v-if="isPlaceholder" class="caveat">
      占位模式下该数值为构造的演示数据，仅用于展示刻度。
    </p>
  </section>
</template>

<style scoped>
.scale {
  padding-top: 4px;
}

.head {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
}

.note {
  font-size: 12px;
}

.note code {
  font-family: var(--mono);
  font-size: 0.92em;
}

.track {
  position: relative;
  height: 26px;
  /* 上面留出数值那一行的位置，别让它压到 .head */
  margin-top: 34px;
  border-radius: 3px;
  overflow: visible;
  background: var(--code-bg);
}

.track.faint {
  opacity: 0.72;
}

.zone {
  position: absolute;
  top: 0;
  height: 100%;
}

/* 三个区间的深浅按「代价」排：越往右越省事，颜色越实 */
.z-reject {
  left: 0;
  background: var(--rule);
}

.z-escalate {
  background: var(--blue-1);
}

.z-accept {
  background: var(--blue-3);
}

.tick {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 1px;
  background: var(--surface);
  box-shadow: 0 0 0 1px var(--rule-strong);
}

/* marker 高度即针长，translate(-50%, -50%) 后垂直居中；数值 absolute 挂在锚点上方。
   若数值放正常流会撑高 marker 使针偏移，并与下方 .axis 标签重叠 */
.marker {
  position: absolute;
  top: 50%;
  transform: translate(-50%, -50%);
  width: 3px;
  height: 34px;
}

.pin {
  display: block;
  width: 100%;
  height: 100%;
  background: var(--ink);
  border-radius: 2px;
}

.value {
  position: absolute;
  bottom: 100%;
  left: 50%;
  transform: translateX(-50%);
  margin-bottom: 3px;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink);
  white-space: nowrap;
}

.axis {
  position: relative;
  height: 20px;
  margin-top: 2px;
}

.lbl {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  font-size: 11px;
  color: var(--muted);
  white-space: nowrap;
}

.caption {
  margin-top: 10px;
  font-size: 12px;
  line-height: 1.7;
  max-width: 80ch;
}

.em {
  color: var(--ink);
}

/* 占位提示单独一行 —— 混在正文里会被读过去，它需要被看见 */
.caveat {
  margin-top: 6px;
  font-size: 12px;
  line-height: 1.7;
  color: var(--accent-deep);
  border-left: 2px solid var(--accent);
  padding-left: 10px;
  max-width: 80ch;
}

@media (max-width: 640px) {
  .axis {
    display: none;
  }
  .caption {
    margin-top: 16px;
  }
}
</style>
