/* 后端接口封装：只负责收发 JSON。

   接口：GET /、GET /labels、POST /classify、POST /classify_from_file。
   基址使用相对路径 /api/v1，开发期由 Vite 代理，生产期由 nginx 同源反代。 */

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api/v1'

export class ApiError extends Error {
  constructor(message, code) {
    super(message)
    this.name = 'ApiError'
    this.code = code
  }
}

async function request(path, options = {}) {
  let resp
  try {
    resp = await fetch(`${API_BASE}${path}`, options)
  } catch {
    // 网络层失败：后端未启动或代理不可达。
    throw new ApiError('连不上后端服务。开发期请确认 Flask 已在 8000 端口启动。', 0)
  }

  let data
  try {
    data = await resp.json()
  } catch {
    // 响应不是合法 JSON，通常是服务端错误被兜底或代理返回 HTML。
    throw new ApiError(
      `服务返回了无法解析的响应（HTTP ${resp.status}）`,
      resp.status,
    )
  }

  // 后端统一用 {code, message} 包一层，code !== 200 即失败。
  if (!resp.ok || (data?.code !== undefined && data.code !== 200)) {
    throw new ApiError(data?.message || `请求失败（${data?.code ?? resp.status}）`, data?.code ?? resp.status)
  }
  return data
}

/** 服务状态。该接口不加载模型，模型未就绪时也立即返回，可用作探针。 */
export async function getStatus() {
  const data = await request('/')
  return {
    placeholder: Boolean(data?.stats?.placeholder),
    loadedModels: data?.stats?.loaded_models ?? [],
    escalateAt: data?.stats?.escalate_at ?? null,
    rejectBelow: data?.stats?.reject_below ?? null,
  }
}

/** 类别清单。l1 / l2 是数组清单（下标即类别编号），hierarchy 是类别树。 */
export async function getLabels() {
  const data = await request('/labels')
  return {
    l1: data?.l1 ?? [],
    l2: data?.l2 ?? [],
    hierarchy: data?.hierarchy ?? {},
  }
}

/** 分类。texts 可传字符串或数组，后端两种都接受。 */
export async function classify(texts, topN = 3) {
  const data = await request('/classify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: texts, top_n: topN }),
  })
  return data?.results ?? []
}

/** 上传 txt 批量识别。字段名必须是 'file'，与后端 request.files.get('file') 对齐。 */
export async function classifyFromFile(file) {
  const form = new FormData()
  form.append('file', file, file.name)
  const data = await request('/classify_from_file', { method: 'POST', body: form })
  return {
    results: data?.results ?? [],
    count: data?.count ?? 0,
    truncated: Boolean(data?.truncated),
  }
}
