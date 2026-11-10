<script setup>
import { labels } from '../lib/labels.js'
import { TABS, go } from '../lib/router.js'

defineProps({
  placeholder: { type: Boolean, default: false },
  route: { type: String, default: 'product' },
})
</script>

<template>
  <header class="bar">
    <div class="wrap inner">
      <a class="brand" href="#/" @click.prevent="go('product')">
        <!-- 三条递减横条代表级联：越往下数量越少；透明度递减对应单色阶（越淡 = 越轻量、越靠前），两种主题下均成立 -->
        <span class="mark" aria-hidden="true">
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none">
            <rect x="3" y="4" width="14" height="3" rx="1.5" fill="currentColor" />
            <rect x="3" y="8.5" width="9.5" height="3" rx="1.5" fill="currentColor" opacity=".74" />
            <rect x="3" y="13" width="5" height="3" rx="1.5" fill="currentColor" opacity=".48" />
          </svg>
        </span>
        <span class="name">层析新闻分类引擎</span>
        <em class="dot">.</em>
      </a>

      <!-- 用 <a href="#/..."> 而非 <button>：保留新开标签页、复制链接、悬停看地址等原生能力 -->
      <nav class="tabs">
        <a
          v-for="t in TABS"
          :key="t.key"
          class="tab"
          :class="{ on: route === t.key }"
          :href="`#${t.path}`"
          :title="t.hint"
          :aria-current="route === t.key ? 'page' : undefined"
        >
          {{ t.zh }}
        </a>
      </nav>

      <span class="right">
        <span v-if="placeholder" class="pill pill-warn">占位模式</span>
        <span v-else-if="labels.l1.length" class="pill">
          <span class="dot-ok"></span>{{ labels.l1.length }} 个频道
        </span>
      </span>
    </div>
  </header>
</template>

<style scoped>
.bar {
  position: sticky;
  /* 刘海屏下粘顶避开状态栏；桌面 env() 取 0，无副作用 */
  top: env(safe-area-inset-top, 0px);
  z-index: 20;
  background: color-mix(in srgb, var(--surface) 86%, transparent);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--rule);
}

.inner {
  display: flex;
  align-items: center;
  gap: 20px;
  height: 60px;
}

/* 不用 gap：品牌名后的收尾「.」会被间距推开像打错，图标间距放在 .mark 的 margin-right 上 */
.brand {
  display: inline-flex;
  align-items: center;
  text-decoration: none;
  color: var(--ink);
  white-space: nowrap;
  flex-shrink: 0;
}

/* 方形 logo：底色块 + 三条横条，圆角 5px。横条用 var(--surface) 不写死 #fff：
   --accent-deep 在暗色主题下翻成浅蓝，跟随 token 才能保证两种主题的对比度 */
.mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 5px;
  background: var(--accent-deep);
  color: var(--surface);
  margin-right: 10px;
}

.mark svg {
  display: block;
}

.name {
  font-size: 15.5px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.dot {
  color: var(--accent);
  font-style: normal;
}

/* ---------- 导航 ----------
   用通栏下划线而非药丸按钮：位置信息不需要实心色块的视觉重量。
   align-self: stretch 让 .tab 撑满顶栏，下划线正好落在 .bar 的 border-bottom 上 */
.tabs {
  display: flex;
  gap: 2px;
  margin-left: auto;
  align-self: stretch;
}

.tab {
  display: flex;
  align-items: center;
  padding: 0 16px;
  font-size: 14.5px;
  color: var(--ink-2);
  text-decoration: none;
  white-space: nowrap;
  border-bottom: 2px solid transparent;
  transition:
    color 0.15s ease,
    border-color 0.15s ease;
}

.tab:hover {
  color: var(--ink);
}

/* 当前页：文字压深 + 主色下划线，不用实心底，视觉重量留给主按钮 */
.tab.on {
  color: var(--ink);
  font-weight: 600;
  border-bottom-color: var(--accent);
}

.right {
  flex-shrink: 0;
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  color: var(--ink-2);
  padding: 5px 12px;
  border: 1px solid var(--rule);
  border-radius: 999px;
  background: var(--panel);
  white-space: nowrap;
}

.dot-ok {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--success);
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--success) 18%, transparent);
}

.pill-warn {
  color: var(--warn);
  border-color: color-mix(in srgb, var(--warn) 40%, var(--rule));
}

/* 窄屏：频道数让位给导航 —— 它只是信任信号，导航是功能 */
@media (max-width: 720px) {
  .right {
    display: none;
  }
  .brand .name {
    display: none;
  }
}

@media (max-width: 420px) {
  .inner {
    gap: 10px;
  }
  /* 纵向 padding 必须为 0：.tab 靠 stretch 撑满顶栏并居中文字，加了会把下划线顶离顶栏底边 */
  .tab {
    padding: 0 10px;
    font-size: 13px;
  }
}
</style>
