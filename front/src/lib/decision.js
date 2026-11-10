/* ============================================================================
   决策结果解读 —— 把后端 trace 翻译成界面数据

   只靠 decision 看不出升级原因，需结合 trace/rule 给出「为什么升级」；
   文案与分组由前端决定，后端只如实记录过程（契约见 app/extensions.py）。
   trace 只含走过的级，buildStages 与固定三级结构对齐，未走的级标 ran: false。
   ========================================================================= */

/** 三种出口，取值与 app/extensions.py 的 decision 一一对应 */
export const DECISIONS = {
  accept: { zh: '直接采信', en: 'ACCEPT' },
  escalated: { zh: '升级后采信', en: 'ESCALATED' },
  rejected: { zh: '拒识 · 转人工', en: 'REJECTED' },
}

/** 级联的固定结构：trace 中缺失的级用此定义补出「未走」形态。
 *
 *  `reject` 永远匹配不上 trace：拒识是 l3 的裁决词（verdict === 'reject'），
 *  不是一级，所以该条恒显示「未走到」，拒识状态画在 l3 那一行。
 */
const STAGE_DEFS = [
  // `models` 是静态展示名（不带「第 N 级」前缀），供说明文案作主语；
  // `name` 带级别前缀，供轨迹卡片作标题。模型名与 analytics.json 的 cost 字段对齐。
  { key: 'l1', name: '第一级 · fastText + TextCNN', models: 'fastText 与 TextCNN' },
  { key: 'l2', name: '第二级 · RBT3（蒸馏 + int8）', models: 'RBT3' },
  { key: 'l3', name: '第三级 · BERT int8', models: 'BERT' },
  { key: 'reject', name: '拒识出口', models: '' },
]

/** 某一级成员的静态展示名。给「不带具体样本」的说明文案用 */
export function stageModels(key) {
  return STAGE_DEFS.find((d) => d.key === key)?.models ?? ''
}

const MODEL_NAMES = {
  fasttext: 'fastText',
  textcnn: 'TextCNN',
  student: 'RBT3',
  teacher: 'BERT',
}

/** 模型槽位名 → 展示名 */
export function modelName(model) {
  if (!model) return '—'
  return MODEL_NAMES[model] ?? model
}

/** 后端枚举 → 展示文案。后端只给枚举（l1.agree 等），文案由前端维护，
 *  改文案不影响接口含义。 */
const TRIGGERS = {
  'l1.agree': '第一级结论一致',
  'l1.disagree': '第一级结论不一致',
  'l2.uncertain': 'RBT3 置信度低于升级线',
  exhausted: '三级均未给出可信结论',
}

export function triggerText(trigger) {
  return TRIGGERS[trigger] ?? ''
}

/** 0~1 概率 → 0~100 百分数，供画宽度与显示。
 *  必须夹到 [0,1]：fastText 会返回 1.00001 这类哨兵值，否则会出现 100.001%
 *  和溢出容器的进度条。 */
export function toPercent(value) {
  const n = Number(value)
  if (!Number.isFinite(n)) return 0
  return Math.max(0, Math.min(1, n)) * 100
}

/**
 * 后端 trace + 固定三级结构 → 界面级列表
 *
 * 返回每项：`{key, name, state, ran, outputs, models}`
 *
 *      state   'decided'（本级拍板）/ 'passed'（升级下去）/
 *              'rejected'（本级拒识）/ null（未走到）
 *      ran     本级是否实际运行；未运行不画流向箭头
 *
 * 拒识样本 trace 为 3 段（l1/l2/l3），拒识是最后一段的 verdict。
 */
export function buildStages(result) {
  const trace = result?.trace ?? []
  const byKey = Object.fromEntries(trace.map((seg) => [seg.stage, seg]))

  return STAGE_DEFS.map((def) => {
    const seg = byKey[def.key]
    if (!seg) {
      return { ...def, state: null, ran: false, outputs: [], models: [] }
    }

    // verdict 的取值就是后端的三个裁决词，直接当 state 用。
    // 'escalate' 在前端叫 'passed'（这一级没拍板，交给下一级了）——
    // 名字换成从界面角度看的说法，免得和「升级」这个动词混在一起。
    const state =
      seg.verdict === 'accept'
        ? 'decided'
        : seg.verdict === 'reject'
          ? 'rejected'
          : seg.verdict === 'escalate'
            ? 'passed'
            : null

    return {
      ...def,
      state,
      ran: true,
      outputs: seg.outputs ?? [],
      models: seg.models ?? [],
    }
  })
}

/** 第一级两个模型的展示名，例如「fastText 与 TextCNN」
 *
 *  从 trace 实际槽位推导，不写死，避免模型变更后文案说错且无报错；
 *  推不出（占位模式、缺段）时退回中性说法。文案点名模型，不用「两个模型」。
 */
export function l1PairName(result) {
  const stage = buildStages(result).find((s) => s.key === 'l1')
  const names = (stage?.outputs ?? []).map((o) => modelName(o.model))
  return names.length >= 2 ? `${names[0]} 与 ${names[1]}` : stageModels('l1')
}

/** 拍板的那一级。拒识样本返回拒识出口（key === 'reject'） */
export function decidedStage(result) {
  const stages = buildStages(result)
  return (
    stages.find((s) => s.state === 'decided') ??
    stages.find((s) => s.state === 'rejected') ??
    null
  )
}

/** 最终拍板的是哪个模型。拒识时返回 null（没人拍板，是转人工） */
export function decidingModel(result) {
  const stage = decidedStage(result)
  if (!stage || stage.key === 'reject') return null
  return stage.outputs?.[0]?.model ?? null
}

/**
 * 这条样本走了几级
 *
 *  统计 models 非空的 trace 段而非 trace.length：过滤是防御性的，
 *  防止将来 trace 混入不代表一级的段导致级数多算（系统总共只有三级）。
 */
export function levelsUsed(result) {
  return (result?.trace ?? []).filter((seg) => (seg.models ?? []).length > 0).length
}
