<script setup>
/* 应用外壳：读取 hash 路由、拉取一次服务状态并选择页面。 */
import { onMounted, ref } from 'vue'
import AppHeader from './components/AppHeader.vue'
import StatusStrip from './components/StatusStrip.vue'
import ProductPage from './views/ProductPage.vue'
import MetricsPage from './views/MetricsPage.vue'
import ApiPage from './views/ApiPage.vue'
import { getStatus } from './api/client.js'
import { loadLabels } from './lib/labels.js'
import { useRoute } from './lib/router.js'

const route = useRoute()
const status = ref(null)

onMounted(async () => {
  // 类别清单只影响类别名显示，不阻塞首屏。
  loadLabels()
  try {
    status.value = await getStatus()
  } catch {
    // 探针失败不提示；提交时返回可操作的错误。
    status.value = null
  }
})
</script>

<template>
  <AppHeader :route="route" :placeholder="status?.placeholder ?? false" />

  <!-- 占位横幅在所有页面显示；模型状态条不在产品页显示。 -->
  <StatusStrip v-if="status?.placeholder || route !== 'product'" :status="status" />

  <main class="wrap">
    <ProductPage v-if="route === 'product'" />
    <MetricsPage v-else-if="route === 'metrics'" />
    <ApiPage v-else />
  </main>

  <footer class="wrap">
    <hr class="hr" />
    <p class="foot">层析新闻分类引擎 · v0.1</p>
  </footer>
</template>

<style scoped>
footer {
  padding-top: 64px;
  padding-bottom: 40px;
}

.foot {
  margin-top: 16px;
  font-size: 12.5px;
  color: var(--muted);
}
</style>
