/* ============================================================================
   本地 mock 后端 —— 只为「没有 Python 环境时也能看前端」

   ⚠️ 这不是后端，是后端的**影子**。它的唯一用途是让前端在 Flask 没起来时
      也能跑起来看版式。真实后端的唯一实现是 app/v1/prediction.py +
      app/extensions.py，那里才是准的。

   为什么不直接用 Flask：
      有些前端开发环境没有 Python，训练侧环境也不一定装了服务依赖。
      前端要能独立于后端开发，这本来就该有。

   ★ 占位逻辑和 app/placeholder.py::plan **逐行对齐**：
     同一个输入在这里和在真后端上，走哪一级、显示什么，必须一模一样。
     所以这里的场景也是按「字符码之和 % 100」定的，改那边记得改这边。

   跑起来：  npm run mock        （监听 8000，和 Flask 同端口）
             然后另开一个终端 npm run dev
   ========================================================================= */

import { createServer } from 'node:http'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(here, '../..')
const PORT = Number(process.env.MOCK_PORT ?? 8000)

const readLabels = (rel) =>
  readFileSync(resolve(ROOT, rel), 'utf8')
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s && !s.startsWith('#'))

const L1 = readLabels('data/L1_labels.txt')
const L2 = readLabels('data/L2_labels.txt')

// 和 app/config.py 的默认值保持一致
const ESCALATE_AT = 0.85
const REJECT_BELOW = 0.4

// (bucket 上界, 第一级是否一致, 停在哪一级) —— 对齐 _PLACEHOLDER_PLAN
const PLAN = [
  [55, true, 'l1'],
  [80, false, 'l2'],
  [94, false, 'l3'],
  [100, false, 'reject'],
]

function placeholderResult(text, topN = 3) {
  const names = L1.length ? L1 : ['news_others']
  const seed = [...String(text)].reduce((a, c) => a + c.codePointAt(0), 0)
  const bucket = seed % 100
  const [, agree, stop] = PLAN.find((p) => bucket < p[0])

  const pick = (o) => names[(seed * 7 + o * 13) % names.length]
  // 置信度必须和这一级的结论对得上：拒识路径全程低于拒识线，采信的那一级
  // 够得着采信线，只是路过的级夹在两条线中间。对齐 app/extensions.py 的 conf()。
  // 不较真的话，界面上会出现「判了采信、点却画在升级区」这种自相矛盾的展示。
  const conf = (o, sure = false) => {
    let base
    if (stop === 'reject') base = 0.12 + ((seed + o * 29) % 24) / 100
    else if (sure) base = 0.86 + ((seed + o * 29) % 11) / 100
    else base = 0.58 + ((seed + o * 29) % 27) / 100
    return Math.round(base * 1e4) / 1e4
  }

  const top = (label, c) => {
    const out = [{ label, prob: c }]
    const seen = new Set([label])
    for (let i = 1; i < topN; i += 1) {
      const nxt = names[(seed + i * 17 + label.length) % names.length]
      if (seen.has(nxt)) continue
      seen.add(nxt)
      out.push({ label: nxt, prob: Math.round(c * 0.78 ** i * 1e4) / 1e4 })
    }
    return out
  }

  const ftLabel = pick(0)
  const ftConf = conf(0, agree || seed % 2 === 0)
  let cnnLabel = pick(1)
  const cnnConf = conf(1, agree || seed % 3 === 0)
  // 一致 / 分歧都要在**标签本身**上真的成立 —— 采信那条路径的前提就是
  // 两个模型给出同一个答案，只改 decision 不改标签的话，界面上会写着
  // 「结论一致」却并排显示两个不同类别。对齐 app/extensions.py 的同名分支。
  if (agree) {
    cnnLabel = ftLabel
  } else if (cnnLabel === ftLabel) {
    cnnLabel = names[(names.indexOf(ftLabel) + 1) % names.length]
  }

  const trace = [
    {
      stage: 'l1',
      models: ['fasttext', 'textcnn'],
      outputs: [
        { model: 'fasttext', labels: top(ftLabel, ftConf) },
        { model: 'textcnn', labels: top(cnnLabel, cnnConf) },
      ],
      verdict: agree ? 'accept' : 'escalate',
    },
  ]

  // 哪一级拍板，哪一级就 sure；只是路过的级一律留在升级区。
  // 第三级例外 —— 它已经是最后一张牌，没到线也只能采信。
  const l2Label = pick(2)
  const l2Conf = conf(2, stop === 'l2')
  const l3Label = pick(3)
  const l3Conf = conf(3)

  if (stop !== 'l1') {
    trace.push({
      stage: 'l2',
      models: ['student'],
      outputs: [{ model: 'student', labels: top(l2Label, l2Conf) }],
      verdict: stop === 'l2' ? 'accept' : 'escalate',
    })
  }
  if (stop === 'l3' || stop === 'reject') {
    trace.push({
      stage: 'l3',
      models: ['teacher'],
      outputs: [{ model: 'teacher', labels: top(l3Label, l3Conf) }],
      verdict: stop === 'l3' ? 'accept' : 'escalate',
    })
  }
  if (stop === 'reject') {
    trace.push({ stage: 'reject', models: [], outputs: [], verdict: 'reject' })
  }

  const last = trace[trace.length - 1].outputs.length
    ? trace[trace.length - 1]
    : trace[trace.length - 2]
  const labels = last.outputs[0].labels

  return {
    text,
    labels,
    confidence: labels[0].prob,
    decision: { l1: 'accept', l2: 'escalated', l3: 'escalated', reject: 'rejected' }[stop],
    // source 的含义是「这条结论该记在谁头上」。占位数据不属于任何真实模型，
    // 填模型名会让它被静默算进那个模型的成绩里。界面上显示的拍板模型从 trace 取。
    source: 'placeholder',
    // 固定 null：层级一致性是 L1 预测和 L2 预测之间的关系，这里只产出了一级标签，
    // 没有可比的对象。编一个布尔值比编置信度更隐蔽 —— 它看起来不像数据，像结论。
    consistent: null,
    trace,
    rule: {
      escalate_at: ESCALATE_AT,
      reject_below: REJECT_BELOW,
      trigger: { l1: 'l1.agree', l2: 'l1.disagree', l3: 'l2.uncertain', reject: 'exhausted' }[stop],
    },
    message:
      '占位结果，模型尚未接入。把 app/config.py 的 USE_PLACEHOLDER 改为 False 即可切换。',
  }
}

/* ------------------------------------------------------------------ */

const json = (res, body, status = 200) => {
  const payload = JSON.stringify(body)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    // 和 app/__init__.py 的 after_request 一致，方便直接从前端跨域调试
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
  })
  res.end(payload)
}

const readBody = (req) =>
  new Promise((done) => {
    let raw = ''
    req.on('data', (c) => {
      raw += c
    })
    req.on('end', () => done(raw))
  })

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost')
  const path = url.pathname

  if (req.method === 'OPTIONS') return json(res, { code: 200 })

  if (path === '/api/v1/' || path === '/api/v1') {
    return json(res, {
      code: 200,
      message: 'API v1 (mock)',
      stats: {
        placeholder: true,
        loaded_models: [],
        escalate_at: ESCALATE_AT,
        reject_below: REJECT_BELOW,
      },
    })
  }

  if (path === '/api/v1/labels') {
    const hierarchy = {}
    try {
      const lines = readLabels('data/hierarchy.txt')
      for (const line of lines) {
        const [parent, child] = line.split(/\s+/)
        if (!parent || !child) continue
        ;(hierarchy[parent] ??= []).push(child)
      }
    } catch {
      /* 类别树缺失不影响主流程 */
    }
    return json(res, { code: 200, l1: L1, l2: L2, hierarchy })
  }

  if (path === '/api/v1/classify' && req.method === 'POST') {
    let payload = {}
    try {
      payload = JSON.parse((await readBody(req)) || '{}')
    } catch {
      return json(res, { code: 400, message: '请求体不是合法 JSON' }, 400)
    }
    let texts = payload.text
    if (typeof texts === 'string') texts = [texts]
    if (!Array.isArray(texts) || !texts.length) {
      return json(res, { code: 400, message: '缺少 text 字段' }, 400)
    }
    if (texts.length > 500) {
      return json(res, { code: 400, message: `一次最多 500 条，收到 ${texts.length} 条` }, 400)
    }
    const topN = Math.min(10, Math.max(1, Number(payload.top_n ?? 3) || 3))
    return json(res, { code: 200, results: texts.map((t) => placeholderResult(String(t), topN)) })
  }

  return json(res, { code: 404, message: `mock 没有实现这个路由：${path}` }, 404)
})

// ★ 显式绑 127.0.0.1，不要只写 listen(PORT)。
//   在 Windows 上，Node 默认绑 [::] 会和已经占着 127.0.0.1 的 Flask **同时成功** ——
//   于是 8000 端口上两个服务各占一半，curl 127.0.0.1 打到 Flask、
//   curl [::1] 打到 mock，而且不报任何错。绑死 IPv4 才能撞出 EADDRINUSE。
server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`\n[mock] 端口 ${PORT} 已被占用 —— 大概率是真的 Flask 正在跑。\n`)
    console.error('[mock] 这种情况**不需要 mock**：直接 npm run dev，')
    console.error('[mock] Vite 会把 /api 转发给正在跑的 Flask。\n')
    console.error('[mock] 一定要用 mock，就先停掉 Flask，或者换个端口：')
    console.error(`[mock]   MOCK_PORT=8010 npm run mock\n`)
    process.exit(1)
  }
  throw err
})

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[mock] http://127.0.0.1:${PORT}/api/v1/  （占位数据，不是模型输出）`)
  console.log(`[mock] 读到一级类 ${L1.length} 个、二级类 ${L2.length} 个`)
})
