# Model Card · news_cascade int8 部署包

> 发布物：`news_cascade-models-int8-v1.zip`
> 版本：`models-v1`
> 日期：2026-11-10
> 许可证：Apache License 2.0（底座模型声明见 `THIRD_PARTY_NOTICES.md`）

---

## 一、这是什么

这是 `news_cascade` 项目线上服务实际加载的**三级级联模型包**，只包含部署所需的 int8 ONNX 产物和 fastText 产物。它不含训练中间态、torch 原模型、fp32 ONNX，也不含任何训练数据。

三级结构：

| 级 | 模型 | 作用 | 运行时文件 |
| --- | --- | --- | --- |
| 第一级 | fastText + TextCNN | 两个廉价、原理不同的模型；答案一致则直接采信，分歧则升级 | `ft_L1.bin`、`quantized/textcnn/` |
| 第二级 | RBT3 蒸馏 + int8 | 中等成本，处理第一级分歧的样本 | `quantized/distilled/model_int8.onnx` |
| 第三级 | BERT 微调 + int8 | 最高精度、最高成本，处理仍不确定的样本 | `quantized/teacher/model_int8.onnx` |

另有一个**并行的 L2 输出头**：`ft_L2_ova.bin` 输出 313 个二级类候选（`sub_labels`），**不参与级联的升级/拒识决策**。

---

## 二、包内容

解压后放在项目 `model/` 下，目录结构与项目约定一致：

```
model/
├── ft_L1.bin                       第一级 fastText
├── ft_L1.bin.meta.json             类别溯源 sidecar
├── ft_L2_ova.bin                   L2 fastText（并行输出头）
├── ft_L2_ova.bin.meta.json         类别溯源 sidecar
└── quantized/
    ├── textcnn/                    第一级 TextCNN（ONNX，未量化）
    │   ├── model.onnx
    │   ├── textcnn_config.json
    │   ├── vocab.txt
    │   └── export_source.json
    ├── distilled/                  第二级 RBT3 蒸馏（int8 ONNX）
    │   ├── model_int8.onnx
    │   ├── config.json
    │   ├── label_list.txt
    │   ├── special_tokens_map.json
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   ├── vocab.txt
    │   ├── train_config.json
    │   └── export_source.json
    └── teacher/                    第三级 BERT（int8 ONNX）
        ├── model_int8.onnx
        ├── config.json
        ├── label_list.txt
        ├── special_tokens_map.json
        ├── tokenizer.json
        ├── tokenizer_config.json
        ├── vocab.txt
        ├── train_config.json
        └── export_source.json
```

体积约 **180 MiB（26 个文件，解压后）**；Release 压缩包约 **127 MiB**。包内附 `SHA256SUMS.txt`，下载脚本会逐文件校验。

**不包含**：

- `model_fp32.onnx`（量化对照，约 540 MB）
- `train_state.pt`、`bert-base-chinese/`、`bert_teacher/`、`bert_L2/` 等训练中间态（合计约 3.7 GB）
- 任何 `data/` 内容

需要 fp32 或重训：请自行准备数据，按 README 的训练流程重训，再用 `training/model_quantize.py` 导出。fp32 不作为预编译权重提供。

---

## 三、底座模型与修改

| 底座 | 许可证 | 本项目改动 |
| --- | --- | --- |
| `bert-base-chinese`（Google AI Language Team / Hugging Face） | Apache-2.0 | 中文新闻标题分类微调 → 导出 ONNX → 动态量化 int8 |
| `RBT3`（HFL） | Apache-2.0 | 从 teacher 蒸馏 → 导出 ONNX → 动态量化 int8 |

发布物是上述模型的**衍生物**，不是原始权重。相关版权与修改声明见 `NOTICE` 和 `THIRD_PARTY_NOTICES.md`。

---

## 四、训练数据

| 项 | 内容 |
| --- | --- |
| 数据集 | 今日头条多层级新闻分类数据集（第三方采集，非官方） |
| 采集时间 | 2018 年 6 月 |
| 原始规模 | 2,914,000 条 |
| 字段 | 新闻 ID、分类路径、标题、关键词、标签 |
| 本项目清洗后 | L1：2,643,271 条（73 类）；L2：1,806,978 条（313 类） |
| 多标签 | 清洗后约 39.2% 的样本带多个标签，平均 1.508 个/条 |

数据**不随本仓库或模型包分发**。来源、许可状态和使用限制见 `DATA_SOURCE.md`。

---

## 五、评测指标

口径：**Top-N 命中任一真实标签**（多标签任务，单标签 accuracy 会系统性低估模型）。验证集 79,298 条。

| 模型（L1） | Top-1 | Top-3 | Top-5 | 体积 |
| --- | --- | --- | --- | --- |
| fastText | 0.7504 | 0.8979 | 0.9315 | 11.6 MB |
| TextCNN（ONNX） | 0.8196 | 0.9262 | 0.9509 | 19.6 MB |
| RBT3 student（int8） | 0.8370 | 0.9395 | 0.9620 | 37.0 MB |
| BERT teacher（int8） | 0.8588 | 0.9511 | 0.9703 | 98.4 MB |

级联的理论上限（完美升级判据）：**0.8830**。

L2（313 类）fastText ova：Top-1 **0.7426**。

量化前后对比（测试口径）：

| 产物 | Top-1 变化 | Top-3 变化 | 体积 |
| --- | --- | --- | --- |
| student fp32 → int8 | 0.8439 → 0.8370 | 0.9430 → 0.9395 | 147.1 → 37.0 MB |
| teacher fp32 → int8 | 0.8608 → 0.8584 | 0.9521 → 0.9514 | 390.6 → 98.4 MB |

> 以上数字来自项目自己的评测脚本；不同切分、不同口径不能直接横比。完整实验记录见仓库 `docs/实验记录.md`、`docs/阈值依据.md`。

---

## 六、预期用途

**适合：**

- 中文新闻标题的多层级分类研究与教学；
- 级联决策、风险-覆盖率、拒识机制的研究与演示；
- 作为「成本敏感型文本分类」的参考实现；
- 本地部署、接口联调、前端演示。

**不适合：**

- 直接作为平台内容审核或推荐系统的唯一决策依据；
- 对 2018 年以后的新领域、新话题做高精度分类（数据时效性有限）；
- 需要多语言、正文理解、细粒度实体识别的场景；
- 任何需要法律合规保证的生产场景（数据许可状态不明确）。

---

## 七、局限与风险

1. **数据时效性**：训练数据来自 2018 年 6 月的今日头条标题，类别体系和语言风格都带有当时的平台特征。
2. **只有标题**：没有正文、作者、来源、时间，模型无法利用这些信号。
3. **类别不均衡**：清洗后仍有长尾类别，少数类的召回率明显低于头部类。
4. **多标签**：约 39% 的样本有多个正确标签，Top-1 指标天然受限；单标签 accuracy 不适合作为主指标。
5. **量化损失**：发布的 int8 权重比 fp32 低约 0.002~0.007 Top-1；这是部署形态的既定取舍。
6. **拒识不是审核结论**：`rejected` 只表示模型不确定、建议人工复核，不代表内容违规。
7. **数据许可风险**：数据集为第三方采集，许可状态不明确；模型权重作为其衍生物，同样建议仅用于研究。

---

## 八、许可与引用

- 本项目代码与模型权重：**Apache License 2.0**，见 `LICENSE`。
- 底座模型：`bert-base-chinese`、`RBT3`，均为 Apache-2.0，见 `THIRD_PARTY_NOTICES.md`。
- 数据集：**不在 Apache-2.0 覆盖范围内**，见 `DATA_SOURCE.md`。

如果使用本模型包，建议注明：

> 使用了 news_cascade 发布的 int8 级联模型包（models-v1），底座为 bert-base-chinese 与 RBT3，训练数据为第三方公开的今日头条多层级新闻分类数据集（非官方，许可状态不明确）。

---

维护者：`Hmr (Jianlin Hao)`
联系方式：`18286875887@163.com`
