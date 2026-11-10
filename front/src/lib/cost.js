/* 算力模型：级联相对 BERT 单跑的耗时与节省比例。

   单条耗时为纯 CPU 实测值（tools/time_tiers.py，n=256，取三轮最快）。 */

/** 第一级两个模型都执行，耗时相加。 */
export const MS_L1 = 0.1 + 0.18   // fastText + TextCNN
export const MS_L2 = 1.98         // RBT3 蒸馏 + int8
export const MS_L3 = 7.45         // BERT int8

/**
 * 级联每条样本的平均模型耗时。
 *
 * 轻量两级跑满（每条都过），RBT3 和 BERT 按各自的实际流量摊。
 *
 * @param {number} teacherTraffic 教师模型的调用率（0~1）
 * @param {number} l2Share        第二级实际拍板的占比（0~1）
 */
export function cascadeMs(teacherTraffic, l2Share) {
  return MS_L1 + l2Share * MS_L2 + teacherTraffic * MS_L3
}

/**
 * 相对「单跑 BERT」省下的算力，返回 0~1。
 *
 * 省的是算力而非调用率：教师调用率 8.08%，平均算力 17.6%，
 * 因为轻量两级每条都要跑。
 */
export function savingRatio(teacherTraffic, l2Share) {
  return 1 - cascadeMs(teacherTraffic, l2Share) / MS_L3
}
