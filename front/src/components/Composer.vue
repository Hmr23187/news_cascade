<script setup>
import { ref } from 'vue'
import { SAMPLES } from '../lib/samples.js'

const props = defineProps({
  loading: { type: Boolean, default: false },
})

const emit = defineEmits(['submit'])

const text = ref('')

function useSample(s) {
  text.value = s.text
}

function submit() {
  const t = text.value.trim()
  if (!t || props.loading) return
  emit('submit', t)
}

/** Ctrl / Cmd + Enter 提交 —— 标题是一行，不该逼人去点按钮 */
function onKeydown(e) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault()
    submit()
  }
}
</script>

<template>
  <section class="composer">
    <label class="eyebrow" for="title-input">输入一条新闻标题</label>

    <div class="field" :class="{ busy: loading }">
      <textarea
        id="title-input"
        v-model="text"
        rows="2"
        maxlength="200"
        spellcheck="false"
        placeholder="例如：央行宣布下调存款准备金率0.5个百分点"
        @keydown="onKeydown"
      />
      <div class="actions">
        <span class="hint muted">Ctrl / ⌘ + Enter</span>
        <button type="button" :disabled="loading || !text.trim()" @click="submit">
          {{ loading ? '识别中…' : '识别' }}
        </button>
      </div>
    </div>

    <div class="samples">
      <span class="eyebrow">示例</span>
      <button
        v-for="s in SAMPLES"
        :key="s.label"
        type="button"
        class="chip"
        :title="s.text"
        @click="useSample(s)"
      >
        {{ s.label }}
      </button>
    </div>
  </section>
</template>

<style scoped>
.composer {
  padding-top: 28px;
}

.field {
  margin-top: 10px;
  background: var(--panel);
  border: 1px solid var(--rule-strong);
  border-radius: var(--radius);
  transition: border-color 0.16s ease;
}

.field:focus-within {
  border-color: var(--accent);
}

textarea {
  display: block;
  width: 100%;
  border: 0;
  background: transparent;
  padding: 16px 18px 8px;
  resize: vertical;
  font-size: 16px;
  line-height: 1.65;
  outline: none;
}

textarea::placeholder {
  color: var(--muted);
}

.actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 14px;
  padding: 0 14px 12px;
}

.hint {
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.04em;
}

button[type='button']:not(.chip) {
  border: 1px solid var(--accent);
  background: var(--accent);
  color: #fff;
  border-radius: var(--radius-sm);
  padding: 7px 20px;
  font-size: 14px;
  transition: background 0.16s ease;
}

button[type='button']:not(.chip):hover:not(:disabled) {
  background: var(--accent-deep);
  border-color: var(--accent-deep);
}

button:disabled {
  opacity: 0.42;
  cursor: not-allowed;
}

.samples {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 12px;
}

.chip {
  border: 1px solid var(--rule);
  background: transparent;
  color: var(--ink-2);
  border-radius: 999px;
  padding: 3px 12px;
  font-size: 12.5px;
  transition:
    border-color 0.16s ease,
    color 0.16s ease;
}

.chip:hover {
  border-color: var(--accent);
  color: var(--accent);
}
</style>
