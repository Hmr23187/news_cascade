# 第三方组件与模型声明

本仓库的代码和本项目训练的模型权重采用 Apache License 2.0。以下第三方组件、底座模型和数据集的许可证**不属于** Apache-2.0，使用时需分别遵守。

---

## 一、底座模型（发布的 int8 权重是它们的衍生物）

### 1. bert-base-chinese

| 项 | 内容 |
| --- | --- |
| 提供方 | Google AI Language Team / Hugging Face |
| 许可证 | Apache License 2.0 |
| 模型页 | https://huggingface.co/google-bert/bert-base-chinese |
| 本项目如何使用 | 作为第三级 teacher 和 L2 BERT 的初始化权重，在此基础上做微调 |
| 修改说明 | 本项目对其进行了中文新闻标题分类微调，并导出为 ONNX、动态量化为 int8 |

### 2. RBT3

| 项 | 内容 |
| --- | --- |
| 提供方 | HFL（哈尔滨工业大学社会计算与信息检索研究中心） |
| 许可证 | Apache License 2.0 |
| 模型页 | https://huggingface.co/hfl/rbt3 |
| 本项目如何使用 | 作为第二级 student 的初始化权重，从 teacher 蒸馏 |
| 修改说明 | 本项目对其进行了蒸馏训练，并导出为 ONNX、动态量化为 int8 |

> 发布的 `news_cascade-models-int8-v1.zip` 里只有本项目导出的 int8 ONNX 和配套 tokenizer/config，不包含上述底座模型的原始权重。
>
> Apache-2.0 要求保留版权、专利、商标和归属声明，并对修改过的文件作出显著说明。本文件与仓库根目录的 `NOTICE` 就是履行这项义务。

---

## 二、运行时依赖

以下依赖通过 pip / npm / 基础镜像安装，**没有以源码形式内嵌在本仓库中**；列出许可证是为了方便使用者审计。

### 2.1 在线服务与推理

| 组件 | 版本（requirements.txt） | 许可证 | 项目 |
| --- | --- | --- | --- |
| Flask | 3.1.3 | BSD-3-Clause | https://github.com/pallets/flask |
| gunicorn | 26.0.0 | MIT | https://github.com/benoitc/gunicorn |
| onnxruntime | 1.30.0 | MIT | https://github.com/microsoft/onnxruntime |
| transformers | 4.35.2 | Apache-2.0 | https://github.com/huggingface/transformers |
| fastText | fasttext-wheel 0.9.2 | MIT | https://github.com/facebookresearch/fastText |
| jieba | 0.42.1 | MIT | https://github.com/fxsjy/jieba |
| NumPy | 2.5.3 | BSD-3-Clause | https://github.com/numpy/numpy |

### 2.2 开发与测试

| 组件 | 版本（requirements-dev.txt） | 许可证 | 项目 |
| --- | --- | --- | --- |
| pytest | 8.4.2 | MIT | https://github.com/pytest-dev/pytest |
| pytest-cov | 7.1.0 | MIT | https://github.com/pytest-dev/pytest-cov |
| Requests | 2.32.5 | Apache-2.0 | https://github.com/psf/requests |

### 2.3 离线训练

| 组件 | 许可证 | 项目 |
| --- | --- | --- |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| scikit-learn | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |

### 2.4 前端与部署

| 组件 | 许可证 | 项目 |
| --- | --- | --- |
| Vue 3 | MIT | https://github.com/vuejs/core |
| Vite | MIT | https://github.com/vitejs/vite |
| Nginx | BSD-2-Clause | https://nginx.org/ |
| Python 3.12（基础镜像） | PSF-2.0 | https://www.python.org/psf/license/ |

> 版本号以 `requirements.txt`、`requirements-dev.txt` / `package.json` 为准；未固定的依赖以实际安装版本为准。各依赖的完整许可证文本在其发行包中提供。

---

## 三、数据集

训练数据**不随本仓库分发**，也**不在 Apache-2.0 的覆盖范围内**。数据来源、公开获取链路、许可状态和使用限制见：

- [DATA_SOURCE.md](DATA_SOURCE.md)

简要结论：

- 数据由第三方从今日头条客户端采集，2018 年 6 月，291.4 万条；
- 原始多层级仓库未声明许可证；本项目使用的镜像自述 WTFPL，但该声明不能代表版权方；
- 本项目与今日头条/字节跳动无关联，未获官方授权；
- 仅建议用于技术研究与学习，商用请更换数据源或取得授权。

---

## 四、文档中的样本示意

`docs/数据节选.md`、`docs/样本展示.md` 等文档只保留少量**改写后的示意文本**，不是原始新闻标题，仅用于说明数据结构，不构成再授权。如认为展示不当，请联系 `18286875887@163.com`。

---

## 五、联系方式

维护者：`Hmr (Jianlin Hao)`
邮箱：`18286875887@163.com`
