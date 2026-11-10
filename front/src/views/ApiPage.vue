<script setup>
/* ============================================================================
   API 文档 —— 给接入方看

   请求体与返回均抓自真实服务，非按代码推演，保证字段可直接照抄。
   labels[].prob 第 2 名起为 null 是有意留空：fastText top-k 概率为复制值，
   名次可信、概率不可信（见 infer/fasttext_model.py 坑 2）。
   ========================================================================= */
import { onUnmounted, ref } from 'vue'

const ENDPOINTS = [
  { m: 'POST', path: '/api/v1/classify', zh: '分类。text 接受字符串或数组。' },
  { m: 'POST', path: '/api/v1/classify_from_file', zh: '上传 txt，一行一条，UTF-8 或 GBK。' },
  { m: 'GET', path: '/api/v1/labels', zh: '类别清单与层级树。返回 slug，中文名需自行映射。' },
  { m: 'GET', path: '/api/v1/', zh: '服务状态：已加载的模型与两个阈值。不加载模型，可用作探针。' },
]

const REQ = `{
  "text": ["央行宣布下调存款准备金率0.5个百分点"],
  "top_n": 3
}`

const RES = `{
  "code": 200,
  "results": [
    {
      "text": "央行宣布下调存款准备金率0.5个百分点",
      "decision": "accept",
      "confidence": 1.0,
      "consistent": true,
      "source": "fasttext",
      "rule": {
        "escalate_at": 0.7,
        "reject_below": 0.6,
        "trigger": "l1.agree"
      },
      "labels": [
        { "label": "news_finance",      "prob": 1.0 },
        { "label": "positive_selfless", "prob": null },
        { "label": "news_regimen",      "prob": null }
      ],
      "sub_labels": [
        { "label": "financing",      "prob": 1.0 },
        { "label": "macro_economic", "prob": null },
        { "label": "text_editor",    "prob": null }
      ],
      "trace": [
        {
          "stage": "l1",
          "verdict": "accept",
          "models": ["fasttext", "textcnn"],
          "outputs": [
            {
              "model": "fasttext",
              "labels": [
                { "label": "news_finance",           "prob": 1.0 },
                { "label": "positive_selfless",      "prob": null },
                { "label": "news_regimen",           "prob": null }
              ]
            },
            {
              "model": "textcnn",
              "labels": [
                { "label": "news_finance",           "prob": 0.9954 },
                { "label": "news_tech",              "prob": 0.0661 },
                { "label": "news_politics_general",  "prob": 0.0604 }
              ]
            }
          ]
        }
      ]
    }
  ]
}`

/* FIELDS 是用户可见的文档正文，非代码注释：模板用 {{ f.v }} 文本插值，
   markdown 语法会连同星号原样显示，强调请用「注意：」这类词。 */
const FIELDS = [
  {
    k: 'decision',
    v: 'accept / escalated / rejected 三个取值，对应三个出口：'
      + '第一级直接采信、升级到更强模型后采信、转人工复核。',
  },
  {
    k: 'labels[].prob',
    v: '注意：只有第 1 名有值，第 2 名起一律为 null。这不是「尚未计算完成」，而是有意留空 ——'
      + ' fastText 的 top-k 概率是伪造的（把第 1 名的值复制了 k 份）。'
      + '要排名可用，要概率只信第 1 个。',
  },
  {
    k: 'consistent',
    v: '三值：true / false / null。跨层级的两个预测结论一致为 true，不一致为 false，'
      + '只有一路给出结果、无法比较时为 null。级联的升级判据用的就是它。',
  },
  {
    k: 'sub_labels',
    v: '二级类，与 labels 同构。注意：拒识时该字段整体为 null —— 直接取 sub_labels[0] 会抛异常。',
  },
  {
    k: 'rule.trigger',
    v: '该样本走这个出口的原因。l1.agree 表示第一级两个模型结论一致，直接采信。',
  },
  {
    k: 'trace[].outputs',
    v: '该级每个模型各自的原始输出，不只是作出最终判定的那个。'
      + '分歧需要被保留，不做跨模型投票合并。',
  },
]

const copied = ref('')
const failed = ref('')
let timer = null

/** 复制。失败时如实提示，不显示假的「已复制」：非 https 且非 localhost 时
 *  navigator.clipboard 不存在。 */
async function copy(text, key) {
  let ok = false
  try {
    await navigator.clipboard.writeText(text)
    ok = true
  } catch {
    try {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.setAttribute('readonly', '')
      ta.style.cssText = 'position:fixed;top:-9999px;opacity:0'
      document.body.appendChild(ta)
      ta.select()
      ok = document.execCommand('copy')
      document.body.removeChild(ta)
    } catch {
      ok = false
    }
  }
  clearTimeout(timer)
  if (ok) {
    copied.value = key
    failed.value = ''
  } else {
    failed.value = key
    copied.value = ''
  }
  timer = setTimeout(() => {
    copied.value = ''
    failed.value = ''
  }, 2000)
}

onUnmounted(() => clearTimeout(timer))
</script>

<template>
  <section class="head">
    <p class="eyebrow">API 文档</p>
    <h1>四个接口，接入任一即可运行</h1>
    <p class="lede">
      基址 <code>/api/v1</code>。同源、无鉴权、无 SDK，一次 POST 即完成全部接入。
    </p>
  </section>

  <section class="block">
    <h2>接口清单</h2>
    <ul class="eps">
      <li v-for="e in ENDPOINTS" :key="e.path">
        <span class="m" :class="e.m === 'GET' ? 'g' : 'p'">{{ e.m }}</span>
        <code class="p-path">{{ e.path }}</code>
        <span class="d">{{ e.zh }}</span>
      </li>
    </ul>
  </section>

  <section class="block">
    <h2>一次真实的请求与返回</h2>
    <p class="hint">
      以下两段抓取自运行中的服务，非依据代码构造的示例。
      <code>text</code> 接受字符串或数组；空数组返回 400。
    </p>

    <div class="codes">
      <figure class="code">
        <figcaption>
          <span>请求体</span>
          <button type="button" @click="copy(REQ, 'req')">
            {{ copied === 'req' ? '已复制' : failed === 'req' ? '请手动选中' : '复制' }}
          </button>
        </figcaption>
        <pre>{{ REQ }}</pre>
      </figure>

      <figure class="code">
        <figcaption>
          <span>返回 · HTTP 200</span>
          <button type="button" @click="copy(RES, 'res')">
            {{ copied === 'res' ? '已复制' : failed === 'res' ? '请手动选中' : '复制' }}
          </button>
        </figcaption>
        <pre class="tall">{{ RES }}</pre>
      </figure>
    </div>
  </section>

  <section class="block">
    <h2>容易误用的几个字段</h2>
    <dl class="fields">
      <template v-for="f in FIELDS" :key="f.k">
        <dt><code>{{ f.k }}</code></dt>
        <dd>{{ f.v }}</dd>
      </template>
    </dl>
  </section>
</template>

<style scoped>
.head {
  padding: 46px 0 4px;
}

.eyebrow {
  font-family: var(--mono);
  font-size: 12px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--accent);
  font-weight: 600;
}

h1 {
  margin-top: 12px;
  font-size: clamp(24px, 3.4vw, 32px);
  font-weight: 800;
  letter-spacing: -0.02em;
}

.lede {
  margin-top: 14px;
  font-size: 15px;
  line-height: 1.8;
  color: var(--ink-2);
  max-width: 60ch;
}

.block {
  margin-top: 52px;
}

h2 {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.01em;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--rule);
}

.hint {
  margin-top: 14px;
  font-size: 13.5px;
  line-height: 1.8;
  color: var(--ink-2);
  max-width: 66ch;
}

code {
  font-family: var(--mono);
  font-size: 0.88em;
  background: var(--code-bg);
  border: 1px solid var(--rule);
  border-radius: 4px;
  padding: 1px 5px;
  color: var(--ink);
}

/* ---------- 接口清单：分隔线，不用卡片 ---------- */
.eps {
  list-style: none;
  margin-top: 4px;
}

.eps li {
  display: flex;
  align-items: baseline;
  gap: 14px;
  padding: 13px 0;
  border-bottom: 1px solid var(--rule);
  flex-wrap: wrap;
}

.m {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  padding: 2px 8px;
  border-radius: 4px;
  flex-shrink: 0;
  width: 46px;
  text-align: center;
}

.m.p {
  background: var(--accent-deep);
  color: #fff;
}

.m.g {
  background: transparent;
  color: var(--ink-2);
  border: 1px solid var(--rule-strong);
}

/* min-width 用 ch：路径是等宽字体，最长路径 26 字符，给 27ch 可让说明列对齐；
   ch 随 font-size 缩放，改字号不会错位。 */
.p-path {
  background: none;
  border: 0;
  padding: 0;
  font-size: 13.5px;
  font-weight: 600;
  flex-shrink: 0;
  min-width: 27ch;
}

.d {
  flex: 1;
  min-width: 200px;
  font-size: 13px;
  line-height: 1.7;
  color: var(--ink-2);
}

/* ---------- 代码块 ---------- */
.codes {
  display: grid;
  gap: 18px;
  margin-top: 18px;
}

.code {
  border: 1px solid var(--rule);
  border-radius: var(--radius-sm);
  overflow: hidden;
  background: var(--code-bg);
}

.code figcaption {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 14px;
  background: var(--panel);
  border-bottom: 1px solid var(--rule);
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--muted);
  letter-spacing: 0.04em;
}

.code button {
  font: inherit;
  font-family: var(--sans);
  font-size: 12px;
  color: var(--ink-2);
  background: var(--surface);
  border: 1px solid var(--rule-strong);
  border-radius: 999px;
  padding: 3px 12px;
  cursor: pointer;
  white-space: nowrap;
}

.code button:hover {
  color: var(--accent-deep);
  border-color: var(--accent);
}

.code pre {
  margin: 0;
  padding: 16px;
  overflow: auto;
  font-family: var(--mono);
  font-size: 12.5px;
  line-height: 1.7;
  color: var(--ink);
  tab-size: 2;
}

/* 返回那份有 70 行，封顶让它自己滚 —— 不然这一页重心全被它拉走 */
.code pre.tall {
  max-height: 470px;
}

/* ---------- 字段说明 ---------- */
.fields {
  display: grid;
  grid-template-columns: minmax(140px, 200px) 1fr;
  gap: 0;
  margin-top: 4px;
}

.fields dt {
  padding: 14px 20px 14px 0;
  border-bottom: 1px solid var(--rule);
  align-self: start;
}

.fields dt code {
  font-size: 12.5px;
  font-weight: 600;
}

.fields dd {
  padding: 14px 0;
  border-bottom: 1px solid var(--rule);
  font-size: 13px;
  line-height: 1.8;
  color: var(--ink-2);
  margin: 0;
}

@media (max-width: 640px) {
  .fields {
    grid-template-columns: 1fr;
  }
  .fields dt {
    padding-bottom: 4px;
    border-bottom: 0;
  }
  .fields dd {
    padding-top: 0;
  }
}

@media (max-width: 420px) {
  .m {
    width: 42px;
  }
}
</style>
