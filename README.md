# news_cascade · 中文新闻多层级分类与级联决策

> 多级新闻分类审核｜分歧驱动级联决策｜知识蒸馏｜INT8 量化｜长尾 NLP 多标签分类，CPU 轻量推理系统

> 一个不只输出标签，还输出「这个结果有多可信、该不该转人工」的文本分类系统。

本项目是面向新闻内容审核场景的多级分类系统，解决工业场景下大模型推理成本高、纯小模型精度不足、多标签标签互斥失真、长尾类别效果差、数据集跨样本泄漏、线上线下指标漂移等典型痛点。自研分歧驱动级联判定策略替代传统置信度阈值调参；采用逐元 BCE 知识蒸馏规避 Softmax-KL 带来的标签互斥问题；搭配长尾类别剪枝、多标签 BCE 输出头做长尾优化；整套链路支持 ONNX INT8 量化压缩，实现纯 CPU 环境低成本部署。整套项目包含完整的数据清洗、泄漏校验、训练蒸馏、量化导出、线上推理服务、全链路评测方案，可用于 NLP 多标签分类、级联大模型推理降本、轻量化模型落地学习参考。

- 语言：Python 3.12
- 服务：Flask + gunicorn + Nginx
- 模型：fastText / TextCNN / RBT3 / BERT，三级级联；TextCNN 与 BERT 系走 ONNX，BERT 系 int8 量化
- 前端：Vue 3 + Vite
- 许可证：Apache-2.0（数据不在许可范围内，见 [DATA_SOURCE.md](DATA_SOURCE.md)）

---

## 一、这个项目解决什么问题

新闻平台每天要处理海量标题，需要把它们分到对应的频道。但真实场景里，「分得准」只是问题的一半，另一半是**成本**：

- 最准的模型（BERT 级）单条推理要十几毫秒，全量流量都走它，机器成本扛不住；
- 最便宜的模型（fastText 级）快 100 倍，但准确率差好几个点，不能全信；
- 而**不是所有样本都值得用最强的模型** —— 大部分标题其实很好判。

所以真正的问题是：**怎么在成本约束下，决定每一条样本由谁来判？**

本项目的答案是**级联（cascade）**：用由便宜到贵的多个模型依次处理，每个模型只处理前一级搞不定的样本。最终输出不只是标签，还包括：

- `decision`：`accept` / `escalated` / `rejected`；
- `confidence` 和 `top_n` 候选；
- `sub_labels`：二级类候选；
- `consistent`：一级类和二级类是否自洽。

---

## 二、级联怎么工作

```text
                 全部流量
                     │
        ┌────────────▼────────────┐
        │  第一级  fastText + CNN  │   两个廉价的、原理不同的模型
        │  （便宜、快）             │
        └────────────┬────────────┘
                     │
          两者意见一致 ──► 直接采信 ──► accept
                     │
          两者意见分歧
                     │
        ┌────────────▼────────────┐
        │  第二级  RBT3            │   蒸馏得到的中等规模模型
        │  （中等成本）             │
        └────────────┬────────────┘
                     │
          有把握 ──► escalated
                     │
          仍不确定
                     │
        ┌────────────▼────────────┐
        │  第三级  BERT            │   精度最高、成本最高
        └────────────┬────────────┘
                     │
          仍有把握 ──► escalated
                     │
          全程置信度过低
                     │
                     ▼
                rejected（拒识）──► 转人工
```

**三个关键设计：**

1. **第一级放两个模型，而不是一个。** 两个原理不同的模型（词袋 vs 局部卷积）给出同一个答案时，「一致」本身就是可信度的证据。
2. **升级判据不是「置信度低」，而是「模型间分歧」。** 神经网络的置信度普遍过度自信；两个独立模型是否给出同一答案，是独立于单个模型的证据。详细论证见 `common/selectors.py`。
3. **最后有「拒识」出口。** `decision='rejected'` 表示「这条我不确定，请人工处理」。一个对任何输入都敢给答案的模型，不能被自动化流程安全地调用。

另有一个并行的 **L2 输出头**：`ft_L2_ova.bin` 输出 313 个二级类候选（`sub_labels`）。它**不占级联槽位、不参与任何阈值判断** —— 级联问「该不该信」，L2 问「信了的话细分是哪个」。它是**可选附加输出**：未配置，或加载/推理失败时，`sub_labels` 为 `null`，主分类照常返回。

---

## 三、评测结果

口径：**Top-N 命中任一真实标签**。这是多标签任务（清洗后约 39.2% 的样本带多个标签，平均 1.508 个/条），单标签 accuracy 会系统性低估模型。验证集 79,298 条。

| 模型（L1） | Top-1 | Top-3 | Top-5 | 体积 |
| --- | --- | --- | --- | --- |
| fastText | 0.7504 | 0.8979 | 0.9315 | 11.6 MB |
| TextCNN（ONNX） | 0.8196 | 0.9262 | 0.9509 | 19.6 MB |
| RBT3 student（int8） | 0.8370 | 0.9395 | 0.9620 | 37.0 MB |
| BERT teacher（int8） | **0.8588** | 0.9511 | 0.9703 | 98.4 MB |

- **级联的理论上限（完美升级判据）：0.8830**，比第一级 fastText 的 0.7504 高 0.1326。
- L2（313 类）fastText ova：Top-1 **0.7426**。
- 本地全量测试：**265 passed，12 skipped**（2026-12-01，起占位服务；未起服务时 238 passed、38 skipped，跳过的是接口用例）。

> 不同切分、不同口径的数字不能直接横比。完整实验记录见 `docs/实验记录.md` 与 `docs/阈值依据.md`。

---

## 四、技术栈

| 层 | 用什么 |
| --- | --- |
| 在线服务 | Flask（应用工厂 + 蓝图）、gunicorn |
| 第一级模型 | fastText、TextCNN |
| 第二/三级模型 | RBT3（蒸馏）、BERT 微调 |
| 部署形态 | 三级全部 ONNX（onnxruntime）；第二三级 int8 量化。目的不是「部署加速」，而是让线上不装 torch |
| 离线训练 | PyTorch、transformers、scikit-learn |
| 前端 | Vue 3 + Vite |
| 部署 | Docker Compose + Nginx |

四视图、依赖方向与架构红线自检见 [docs/架构.md](docs/架构.md)。

---

## 五、快速开始

### 1. 环境

```bash
conda create -n news_cascade python=3.12
conda activate news_cascade
pip install -r requirements.txt
```

训练相关依赖（torch / transformers）单独装，不要塞进服务环境：

```bash
pip install -r requirements-train.txt
```

测试 / 开发依赖（pytest、pytest-cov、requests）单独装，不进入生产镜像：

```bash
pip install -r requirements-dev.txt
```

### 2. 获取数据

**数据不随本仓库分发。** 本项目使用第三方公开发布的「今日头条多层级新闻分类数据集」（2018 年 6 月采集，291.4 万条，1000+ 多级分类）。它不是字节跳动/今日头条的官方数据集，许可状态不明确，**仅建议用于技术研究与学习**。完整说明见 [DATA_SOURCE.md](DATA_SOURCE.md)。

```bash
# 1) 从 GitHub 镜像下载原始数据（5 个分片，合并后约 686 MB）
python scripts/download_data.py

# 2) 解析、清洗、切分（生成 data/raw/L1_*.txt、L2_*.txt 和新清单）
python -m training.data_clean

# 3) 校验手里的数据和清单是否一致
python -m training.data_manifest --verify
```

校验不通过就不要开始训练 —— 拿错数据训出来的东西，所有指标都没有意义。

**数据不进版本库**（原始文件 686 MB，且许可状态不明确），`data/raw/`、`data/pre/` 都在 `.gitignore` 里。仓库只保留类别清单、类别树和数据版本清单。

### 3. 获取模型

线上实际加载的 int8 部署包通过 GitHub Releases 分发：压缩包约 **127 MiB**，解压后约 **180 MiB**，内含 26 个文件：

```bash
python scripts/download_models.py
```

脚本会下载 `news_cascade-models-int8-v1.zip`、按 `SHA256SUMS.txt` 校验、解压到 `model/`。

**fp32 权重不提供预编译版本。** 需要做量化前后对比或继续训练，请按第 2 步准备数据，自行训练后用 `training/model_quantize.py` 导出。

放完先做骨架自检，不用起服务：

```bash
pytest -m skeleton
```

骨架自检会查配置里声明的每个路径是否真在、两侧引用的是不是同一份。**这一步绿了，模型就算放对了。**

### 4. 起服务

```bash
python wsgi.py                    # 默认 127.0.0.1:8000
curl http://127.0.0.1:8000/api/v1/
```

**占位模式**：没有模型也想先跑通前后端时：

```bash
USE_PLACEHOLDER=true python wsgi.py
```

`/classify` 会返回编造的决策过程，每条响应带 `source="placeholder"`，可以据此识别。

模型到位后：

```bash
USE_PLACEHOLDER=false python wsgi.py
```

> 模型是**惰性加载**的：启动时一个都不加载，第一次请求才加载。好处是没模型的开发环境也能起服务；代价是「路径配错」在第一次请求才暴露。所以起完服务记得真的打一次 `/classify`。

### 5. 容器化部署

```bash
cp .env.example .env
docker compose up --build
```

`docker-compose.yml` 逐路径挂载模型产物，不是把整个 `./model` 挂进去。国内必须先给 Docker 配镜像源，否则 `docker build` 第一步就失败。完整说明见 `docs/部署说明.md`。

### 6. 前端

```bash
cd front && npm install && npm run dev
```

### 7. 测试

先装开发依赖：

```bash
pip install -r requirements-dev.txt
```

```bash
pytest                      # 全部（服务没起时接口测试自动跳过，不会失败）
pytest -m skeleton          # 只跑骨架自检，不需要服务、不需要模型
pytest --cov=app --cov=common --cov=eval --cov=infer --cov-branch \
       --cov-report=term-missing --cov-fail-under=70   # 覆盖率门禁
```

| 标记 | 需要什么 | 测什么 |
| --- | --- | --- |
| `skeleton` | 什么都不需要 | 配置路径是否存在、两侧引用是否同一份、健康检查路由是否注册、类别清单和接口返回是否一致 |
| `smoke` / `api_valid` / `api_invalid` | 服务已启动 | 真实打 HTTP 接口，包括各种无效请求必须是 4xx 而不是 500 |

---

## 六、接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/` | 服务状态（不加载模型，可用作健康检查） |
| GET | `/api/v1/labels` | 类别清单 + 层级树 |
| POST | `/api/v1/classify` | 单条 / 批量分类 |
| POST | `/api/v1/classify_from_file` | 上传 txt 批量分类 |

`/classify` 请求：

```json
{"text": ["标题一", "标题二"], "top_n": 3}
```

响应中每条结果：

```json
{
  "text": "标题一",
  "labels": [{"label": "news_finance", "prob": 0.87}],
  "confidence": 0.87,
  "decision": "accept",
  "source": "fasttext",
  "sub_labels": [{"label": "financing", "prob": 0.64}],
  "consistent": true
}
```

| 字段 | 含义 | 什么时候是 `null` |
| --- | --- | --- |
| `sub_labels` | 二级类候选（313 个类，来自另一个模型）；可选附加输出 | 拒识的样本；这一层没配；或该输出头加载/推理失败（服务会降级并记警告，主分类不受影响） |
| `consistent` | 拍板的一级类是不是二级类的父类 | `sub_labels` 为 `null`；或类别树里查不到这个关系 |

`consistent` 是**三档**：`true` 一致 / `false` 矛盾 / `null` 判不了。`null` 和 `false` 在下游都该看一眼，但含义不同。

`decision` 的三种取值：

| 值 | 含义 | 调用方该怎么做 |
| --- | --- | --- |
| `accept` | 第一级就有把握 | 直接使用 |
| `escalated` | 升级到更强的模型后拍板 | 直接使用（成本已付出） |
| `rejected` | 全程置信度过低 | **不要自动处理**，转人工 |

---

## 七、目录结构

```text
news_cascade/
├── run_pipeline.py        离线流水线入口
├── wsgi.py                Web 服务入口
├── app/                   在线服务侧：应用工厂、配置、级联决策、HTTP 蓝图
├── infer/                 模型推理层（离线在线共用）
├── common/                预处理、类别树、级联结构、判据
├── eval/                  评测工具（多标签 Top-N、风险-覆盖率、校准）
├── training/              数据清洗、训练、蒸馏、量化、评测
├── tools/                 一次性脚本
├── front/                 前端（Vue 3 + Vite）
├── nginx/                 站点入口：静态页 + /api 反代
├── tests/                 骨架自检 / 级联契约 / 接口测试
├── data/                  类别清单与数据版本清单（原始数据不进版本库）
├── model/                 模型产物（不进版本库，从 Release 下载）
└── docs/                  方案文档与实验记录
```

**为什么 `infer/` 和 `common/` 单独一层**：模型推理和判据都是离线和在线共用的 —— 评测必须跑线上真正部署的那个产物、扫线上真正生效的那份判据，否则「离线测出来的点在线上成立」这句话就是假的。放进 `training/` 或 `app/` 都会让另一侧去 import 对方的目录，那条约束就守不住了。

**架构约定：「蓝图只管 HTTP，扩展只管模型。」** `app/v1/prediction.py` 不认识任何模型；`app/extensions.py` 的 `predict()` 是唯一的模型入口。换模型、加一级、改阈值，接口层一个字都不用改。

---

## 八、数据来源与许可

简短版：

- 数据是**第三方从今日头条客户端采集**的多层级新闻分类数据集（2018 年 6 月，291.4 万条），不是字节跳动/今日头条官方发布。
- 原始多层级仓库 `shangshao/toutiao-multilevel-text-classfication-dataset` **未声明许可证**；本项目下载脚本使用的镜像 `hailiang-wang/toutiao-multilevel-text-classfication-dataset` 自述 WTFPL，但该声明不能代表版权方。
- **本项目与今日头条、字节跳动无关联，未获官方授权。**
- 本仓库**不包含**原始数据或清洗后的全量数据；只保留类别清单、类别树和少量脱敏示意文本。
- 仅建议用于技术研究与学习，不建议商业使用或对外内容审核服务；商用请更换为有明确授权的数据源。

完整来源链路、许可状态、删除请求方式见 **[DATA_SOURCE.md](DATA_SOURCE.md)**。

---

## 九、模型与许可

- 本项目代码与发布的 int8 模型权重采用 **Apache License 2.0**，见 [LICENSE](LICENSE)。
- 发布的 int8 ONNX 权重基于 `bert-base-chinese`（Google，Apache-2.0）和 `RBT3`（HFL，Apache-2.0）微调/蒸馏/量化而来，版权与修改声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [NOTICE](NOTICE)。
- 模型包内容、指标、预期用途和局限见 [MODEL_CARD.md](MODEL_CARD.md)。
- **数据集不在 Apache-2.0 覆盖范围内。**

---

## 十、限制与非目标

- 训练数据来自 2018 年 6 月的头条标题，类别体系和语言风格带有当时的平台特征；对之后的新领域、新话题不一定适用。
- 只有标题，没有正文、作者、来源、时间。
- 类别不均衡，长尾类的召回率明显低于头部类。
- 约 39% 的样本有多个正确标签，Top-1 指标天然受限。
- `rejected` 只是「模型不确定，建议人工看」，**不是内容审核结论**。
- 数据集许可状态不明确，模型权重作为其衍生物，同样建议仅用于研究。

---

## 十一、文档

| 文档 | 内容 |
| --- | --- |
| [DATA_SOURCE.md](DATA_SOURCE.md) | 数据来源、许可状态、获取与校验、使用限制 |
| [MODEL_CARD.md](MODEL_CARD.md) | 模型包内容、指标、预期用途、局限 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 底座模型与依赖的许可证 |
| `docs/架构.md` | 业务 / 应用 / 技术 / 数据四视图、依赖方向与红线自检 |
| `docs/技术债.md` | 本次发布明确不处理的债务与待补项 |
| `docs/方案.md` | 方案与取舍 |
| `docs/数据体检.md` | 数据集结构与标注问题 |
| `docs/数据清洗.md` | 清洗规则与前后对比 |
| `docs/实验记录.md` | 全部实验、结论与踩坑 |
| `docs/阈值依据.md` | 两个阈值怎么扫出来的 |
| `docs/部署说明.md` | Docker、Nginx、模型挂载与排错 |

---

## 十二、致谢

- 感谢数据采集者与整理者公开发布这份数据；
- 感谢 Google 的 `bert-base-chinese` 和 HFL 的 `RBT3` 作为底座模型；
- 感谢 fastText、PyTorch、ONNX Runtime、transformers、Flask、Vue 等开源项目。

---

## License

[Apache License 2.0](LICENSE)。数据不在该许可证覆盖范围内，见 [DATA_SOURCE.md](DATA_SOURCE.md)。
