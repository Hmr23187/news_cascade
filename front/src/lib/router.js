/* 三个 Tab 的 hash 路由。

   使用 URL hash 而非内存状态：刷新不丢当前页，页面链接可直接分享。
   默认使用空 hash（#/）。 */
import { onMounted, onUnmounted, ref } from 'vue'

export const TABS = [
  { key: 'product', path: '/', zh: '产品', hint: '能干什么，直接试' },
  { key: 'metrics', path: '/metrics', zh: '技术指标', hint: '离线评估的四张图' },
  { key: 'api', path: '/api', zh: 'API 文档', hint: '接口与返回样例' },
]

const DEFAULT_KEY = 'product'

/** 读取当前 hash；无法识别的路由回退到首页。 */
function read() {
  const raw = window.location.hash.replace(/^#/, '') || '/'
  return TABS.find((t) => t.path === raw)?.key ?? DEFAULT_KEY
}

const current = ref(DEFAULT_KEY)

/** 组件内使用：返回当前路由的只读 ref，切换请用 go()。 */
export function useRoute() {
  current.value = read()
  const sync = () => { current.value = read() }
  onMounted(() => window.addEventListener('hashchange', sync))
  onUnmounted(() => window.removeEventListener('hashchange', sync))
  return current
}

export function go(key) {
  const tab = TABS.find((t) => t.key === key)
  if (tab && tab.key !== current.value) window.location.hash = tab.path
}
