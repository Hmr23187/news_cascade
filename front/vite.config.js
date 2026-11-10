import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发期：/api 转发到本地后端（Flask 跑在 8000）。
// 生产期：这份配置不参与 —— 由 nginx 把 /api/ 反代到 app 容器（见 nginx/nginx.conf）。
//
// ★ 所以前端代码里**一律用相对路径 /api/v1**，不要写死域名端口。
//   写死 localhost:8000 的东西部署上去必挂，而且开发时看不出来。
// 代理目标默认是 Flask 的 8000。
// 想看 mock 数据、又不想停掉正在跑的 Flask 时，用环境变量换一个：
//     VITE_PROXY_TARGET=http://127.0.0.1:8010 npm run dev
const PROXY_TARGET = process.env.VITE_PROXY_TARGET ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: PROXY_TARGET,
        changeOrigin: true,
      },
    },
  },
})
