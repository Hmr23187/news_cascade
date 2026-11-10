<script setup>
import { computed } from 'vue'

const props = defineProps({
  status: { type: Object, default: null },
})

const pct = (v) => (v == null ? '—' : `${Math.round(Number(v) * 100)}%`)

const models = computed(() => props.status?.loadedModels ?? [])
</script>

<template>
  <!-- 占位模式必须显眼：此时 /classify 返回的是构造的演示数据，不是模型结果 -->
  <div v-if="status?.placeholder" class="note">
    <div class="wrap">
      <p>
        <strong>占位模式</strong>（<code>USE_PLACEHOLDER=true</code>）：以下结果的
        标签、置信度、决策路径均为<strong>构造的演示数据</strong>，非模型预测。
        两类结果的区分见 <code>source</code> 字段，占位时为 <code>placeholder</code>。
      </p>
      <p class="sub">
        将 <code>app/config.py</code> 的 <code>USE_PLACEHOLDER</code> 改为
        <code>False</code> 后本提示自动消失。
      </p>
    </div>
  </div>

  <div v-else-if="status" class="note ready">
    <div class="wrap line">
      <span class="eyebrow">模型已接入</span>
      <span class="dim">{{ models.length ? models.join(' / ') : '—' }}</span>
      <span class="sep" />
      <span class="eyebrow">升级阈值</span>
      <span class="num">{{ pct(status.escalateAt) }}</span>
      <span class="eyebrow">拒识阈值</span>
      <span class="num">{{ pct(status.rejectBelow) }}</span>
    </div>
  </div>
</template>

<style scoped>
/* 两条状态条都不使用红色：占位是状态而非错误，与拒识作为设计出口的口径一致 */
.note {
  border-bottom: 1px solid var(--rule);
  background: var(--accent-wash);
  border-left: 3px solid var(--accent);
}

.note.ready {
  background: transparent;
  border-left: 0;
}

.wrap {
  padding-block: 12px;
}

p {
  font-size: 13px;
  line-height: 1.75;
  color: var(--ink-2);
  max-width: 78ch;
}

p + p {
  margin-top: 4px;
}

strong {
  color: var(--ink);
  /* 荧光笔式高亮：--accent-wash 即高亮底色 */
  background: linear-gradient(transparent 62%, var(--accent-wash) 62%);
  padding: 0 1px;
}

.sub {
  font-size: 12px;
  color: var(--muted);
}

code {
  font-family: var(--mono);
  font-size: 0.9em;
  background: var(--panel);
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 1px 4px;
  color: var(--ink-2);
}

/* 占位横幅底色即 --accent-wash，填充式高亮会失效，改用不依赖底色的
   强调：加粗 + 主色文字 + 主色下划线。 */
.note:not(.ready) strong {
  background: none;
  color: var(--accent-deep);
  border-bottom: 2px solid var(--accent);
  padding-bottom: 1px;
}

.note:not(.ready) code {
  background: transparent;
  border-color: var(--rule-strong);
  color: var(--accent-deep);
}

.line {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 12.5px;
}

.sep {
  width: 1px;
  height: 12px;
  background: var(--rule-strong);
  margin-inline: 4px;
}
</style>
