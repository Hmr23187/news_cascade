<script setup>
/* ============================================================================
   级联流量分配 —— 按最终判定层级切分 100% 横条，括号标出 BERT 实际调用量。

   括号覆盖第三级 + 拒识两段：走到第三级又被拒识的样本同样经过 BERT。
   颜色深浅表示成本（fastText 最浅、BERT 最深）；拒识是出口而非模型，
   沿用站内「拒识 = 虚线/斜纹」的表达（见 styles/tokens.css）。
   ========================================================================= */
import { computed } from 'vue'

const props = defineProps({
  segments: { type: Array, required: true },
  teacherTraffic: { type: Number, required: true },
})

const total = computed(() => props.segments.reduce((a, s) => a + s.share, 0) || 1)

/** 绝对定位（非 flex）：需要 2px 底色缝且累计位置不被 gap 推偏。
 *  缝由两侧各让 1px 拼成，首段左边与末段右边不缩进，右边缘正好落在 100%。 */
const laid = computed(() => {
  let cum = 0
  const last = props.segments.length - 1
  return props.segments.map((s, i) => {
    const start = cum
    cum += s.share
    const li = i === 0 ? 0 : 1
    const ri = i === last ? 0 : 1
    return {
      ...s,
      i,
      style: {
        left: `calc(${(start * 100).toFixed(4)}% + ${li}px)`,
        width: `calc(${(s.share * 100).toFixed(4)}% - ${li + ri}px)`,
      },
      shareText: (s.share * 100).toFixed(2) + '%',
      accText: s.acc === null ? null : (s.acc * 100).toFixed(1) + '%',
    }
  })
})

/** 括号盖住最后两段（第三级采信 + 拒识），左端对齐第三级的视觉左边缘，
 *  偏移量与段间缝同为 1px。 */
const bracket = computed(() => {
  const segs = props.segments
  const start = segs.slice(0, 2).reduce((a, s) => a + s.share, 0)
  return {
    left: `calc(${(start * 100).toFixed(4)}% + 1px)`,
    // 界面文案直接写模型名 BERT，不写「教师模型」角色称谓；
    // 内部字段名（teacher_traffic 等）保持不变。
    title: `BERT 实际调用 ${(props.teacherTraffic * 100).toFixed(2)}%`,
  }
})
</script>

<template>
  <figure class="flow">
    <figcaption class="head">
      <h3>级联流量分配</h3>
      <span class="muted note">按作出最终判定的层级分</span>
    </figcaption>

    <div class="track">
      <span v-for="s in laid" :key="s.key" class="seg" :class="[`s-${s.key}`, {
        'is-first': s.i === 0, 'is-last': s.i === laid.length - 1 }]"
            :style="s.style"
            :title="`${s.zh}　${s.shareText}　${s.n.toLocaleString()} 条`" />
    </div>

    <!-- 括号表示谁真的跑了，覆盖最后两段 -->
    <div class="bracket-row">
      <div class="bracket" :style="{ left: bracket.left }">
        <span class="bracket-lbl">{{ bracket.title }}</span>
      </div>
    </div>

    <ul class="legend">
      <li v-for="s in laid" :key="s.key">
        <span class="sw" :class="`s-${s.key}`" />
        <div>
          <p class="row1">
            {{ s.zh }}
            <b class="num">{{ s.shareText }}</b>
          </p>
          <p class="row2 muted">
            {{ s.cost }}<template v-if="s.accText"> · 正确率 {{ s.accText }}</template>
          </p>
        </div>
      </li>
    </ul>
  </figure>
</template>

<style scoped>
.flow {
  margin: 0;
}

.head {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 12px;
}

h3 {
  font-size: 15px;
  font-weight: 700;
}

.note {
  font-size: 12px;
}

.track {
  position: relative;
  height: 46px;
}

.seg {
  position: absolute;
  top: 0;
  bottom: 0;
  display: block;
  transition: left 0.18s ease, width 0.18s ease;
}

.is-first {
  border-radius: 4px 0 0 4px;
}

.is-last {
  border-radius: 0 4px 4px 0;
}

/* 深浅 = 成本。单色阶，不引第二个色相（见 tokens.css） */
.s-l1 {
  background: var(--blue-1);
}

.s-l2 {
  background: var(--blue-3);
}

.s-l3 {
  background: var(--blue-4);
}

/* 拒识不是第五个模型，是出口 —— 斜纹，和站内其余「拒识 = 虚线」的表达一致 */
.s-rejected {
  background-color: var(--muted);
  background-image: repeating-linear-gradient(
    45deg, transparent 0 3px, var(--panel) 3px 4px);
}

.bracket-row {
  position: relative;
  height: 8px;
  margin-top: 30px;
}

.bracket {
  position: absolute;
  top: 0;
  right: 0;
  height: 8px;
  border-top: 2px solid var(--accent-deep);
  transition: left 0.18s ease;
}

/* 两端的竖脚标明括号覆盖范围到条尾 */
.bracket::before,
.bracket::after {
  content: '';
  position: absolute;
  top: -2px;
  width: 2px;
  height: 6px;
  background: var(--accent-deep);
}

.bracket::before {
  left: 0;
}

.bracket::after {
  right: 0;
}

/* 标签在括号上方右对齐：括号太窄，文字放进去会溢出 */
.bracket-lbl {
  position: absolute;
  right: 0;
  bottom: 4px;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--accent-deep);
  white-space: nowrap;
}

.legend {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
  margin: 20px 0 0;
  padding: 0;
  list-style: none;
}

.legend li {
  display: flex;
  align-items: flex-start;
  gap: 8px;
}

.sw {
  flex: none;
  width: 12px;
  height: 12px;
  margin-top: 3px;
  border-radius: 3px;
}

.row1 {
  font-size: 13px;
  display: flex;
  align-items: baseline;
  gap: 6px;
  flex-wrap: wrap;
}

.row1 b {
  font-weight: 600;
}

.row2 {
  font-size: 11px;
  line-height: 1.5;
}

@media (max-width: 720px) {
  .legend {
    grid-template-columns: repeat(2, 1fr);
  }
}
</style>
