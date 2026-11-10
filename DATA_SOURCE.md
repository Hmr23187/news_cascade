# 数据来源与许可说明

> 这份文档回答三个问题：数据是哪来的、能不能公开传、发布时要声明什么。
> 结论先说：**数据不随本仓库分发；来源必须写清楚；许可状态不干净，只能按「第三方公开发布、非官方」来表述。**

---

## 一、数据集是什么

| 项 | 内容 |
| --- | --- |
| 名称 | 今日头条多层级新闻分类数据集（第三方整理版） |
| 原始来源 | 今日头条客户端 |
| 采集时间 | 2018 年 6 月 |
| 规模 | 2,914,000 条；丢弃字段缺失/空标题后 2,910,138 条；再按 L1/L2 类别过滤后见 `MODEL_CARD.md` |
| 类别 | 1000+ 个多级分类；本项目清洗后使用 L1 73 类 / L2 313 类 |
| 字段 | 新闻 ID、分类路径、标题、关键词、标签 |
| 原始格式 | `ID\|,\|分类路径\|,\|标题\|,\|关键词\|,\|标签` |
| 原始文件大小 | 约 686 MB |

数据里**只有新闻标题**，没有正文、作者、发布时间。这是它相对容易处理的地方，也是它作为分类数据集的主要局限。

---

## 二、公开获取链路

这份数据不是字节跳动官方发布的，而是第三方从今日头条客户端采集后，以公开仓库的形式放到 GitHub 上。可查到的链路如下：

| 环节 | 仓库 | 说明 |
| --- | --- | --- |
| 更早的单级版 | `fateleak/toutiao-text-classfication-dataset` | 38.2 万条、15 类，2018 年 5 月采集；**该仓库现已 404** |
| 单级版镜像 | `BenDerPan/toutiao-text-classfication-dataset` | 上述单级版的现存副本，readme 同样写明「数据来源：今日头条客户端」 |
| 多层级原始仓库 | `shangshao/toutiao-multilevel-text-classfication-dataset` | 2018-06-14 创建，291.4 万条；readme 写明来源、采集时间、格式，**未写许可证** |
| 本项目使用的镜像 | `hailiang-wang/toutiao-multilevel-text-classfication-dataset` | 与 shangshao 文件一致；readme 末尾自述 `WTFPL` |

链接：

- https://github.com/shangshao/toutiao-multilevel-text-classfication-dataset
- https://github.com/hailiang-wang/toutiao-multilevel-text-classfication-dataset
- https://github.com/fateleak/toutiao-text-classfication-dataset （已 404）
- https://github.com/BenDerPan/toutiao-text-classfication-dataset

`scripts/download_data.py` 默认从 `hailiang-wang` 这个镜像下载分片，再合并成 `data/raw/mlc_dataset.txt`。

---

## 三、许可状态

**这是本文档最重要的一节，请不要把它简化成「公开数据集」。**

1. **原始多层级仓库（shangshao）没有 LICENSE 文件，readme 也没有任何许可证声明。**
2. `hailiang-wang` 副本的 readme 末尾写了 `WTFPL`，但它是下游复制者单方面加的，不是版权方声明，也没有证据表明采集者获得了字节跳动的授权。
3. 数据内容是今日头条平台上的新闻标题，**单条标题的版权归原作者/发布方**；291 万条数据的**汇编整体**由采集者主张权利。采集者没有给出清晰的许可，所以这份数据的许可状态是**不明确**的。
4. 上游 `fateleak` 仓库已删除，完整的授权链无法再追溯。

因此，准确表述只有一句：

> 本项目使用的数据由第三方从今日头条客户端采集并公开发布，**不是字节跳动/今日头条的官方数据集，本项目也未获得官方授权**。

不能写成：

- ❌「字节官方公开数据集」
- ❌「已获授权」
- ❌「本项目自有数据」
- ❌「Apache-2.0 授权」（Apache-2.0 只覆盖代码和模型权重，不覆盖数据）

---

## 四、本仓库如何处理数据

### 4.1 不随仓库分发

以下内容**不进版本库、不进 Release**：

- `data/raw/mlc_dataset.txt`（原始 686 MB）
- `data/raw/L1_*.txt`、`L2_*.txt`（清洗切分后的全量数据）
- `data/pre/`（预处理中间产物）

它们在 `.gitignore` 里，clone 下来是空的。这是本项目规避「大规模再分发」风险的关键措施，**不要为了让人「一键跑通」而破坏它**。

### 4.2 仓库里保留什么

| 内容 | 是否保留 | 说明 |
| --- | --- | --- |
| `data/L1_labels.txt` | ✅ | 73 个一级类 slug 清单 |
| `data/L2_labels.txt` | ✅ | 313 个二级类 slug 清单 |
| `data/hierarchy.txt` | ✅ | 类别树，由清洗脚本生成 |
| `data/MANIFEST.txt` | ✅ | 数据版本清单，含每个文件的字节数、行数、SHA256 |
| `docs/数据体检.md`、`docs/数据清洗.md` | ✅ | 数据分析与清洗规则 |
| `docs/数据节选.md`、`docs/样本展示.md` | ✅（少量） | 脱敏示意文本，不是原始新闻标题；仅用于说明数据结构和标注特点 |

类别清单和类别树是从数据里派生出来的**事实性列表**（类名、父子关系），不含新闻内容，风险很低。两份样本文件只保留少量**改写后的示意文本**，不包含原始新闻标题；发布前仍应保留来源说明，并控制篇幅。

### 4.3 样本示意内容的声明

`docs/数据节选.md` 和 `docs/样本展示.md` 中的标题是**改写后的示意文本**，不是原始数据条目：

- 仅用于说明数据结构、类别层级和标注特点；
- 不包含可识别的原始新闻内容，也不构成对原作品的再授权；
- 如果仍认为某条内容展示不当，请联系 `18286875887@163.com`，我们会尽快处理。

---

## 五、其他人怎么获取数据

公开发布后，README 里给出两条路径：

### 5.1 用脚本下载（推荐）

```bash
python scripts/download_data.py
python -m training.data_clean
python -m training.data_manifest --verify
```

说明：

1. `download_data.py` 从 GitHub 镜像下载 5 个分片，合并成 `data/raw/mlc_dataset.txt`（约 686 MB）。
2. `data_clean` 解析、清洗、切分，生成 `data/raw/L1_*.txt`、`L2_*.txt` 和新的 `MANIFEST.txt`。
3. `data_manifest --verify` 校验手里的数据和清单是否一致。**校验不通过就不要开始训练。**

### 5.2 自行向上游获取

如果下载脚本的镜像失效，可以直接从上游仓库取：

- https://github.com/hailiang-wang/toutiao-multilevel-text-classfication-dataset
- https://github.com/shangshao/toutiao-multilevel-text-classfication-dataset

拿到 `mlc_dataset_part_aa ~ ae.zip` 后解压、合并，再跑 `data_clean`。

### 5.3 校验

`data/MANIFEST.txt` 记录了每个数据文件的字节数、行数和 SHA256（换行归一化后计算）。任何来源拿到的数据，都应在清洗后通过：

```bash
python -m training.data_manifest --verify
```

---

## 六、使用限制与风险

1. **仅建议用于技术研究与学习。** 不建议用于商业用途、对外内容审核服务或任何需要承担法律责任的场景。
2. **不构成内容审核结论。** 本项目的输出是模型预测，不是平台的内容审核决定；`rejected` 只表示「模型不确定，建议人工看」。
3. **使用者自行评估合规性。** 数据许可状态不明确，下载、使用、再分发均由使用者自行承担风险。
4. **商用请更换数据源。** 如果要把系统用于生产，应替换为有明确授权、可追溯的数据集，或与权利方取得书面许可。
5. **删除请求。** 如果权利人不希望某条内容被展示，通过 `18286875887@163.com` 联系，我们会删除对应摘录。

---

## 七、引用与致谢

如果这个项目或数据对你的研究有帮助，建议在文档中这样写：

> 本文使用了第三方公开发布的「今日头条多层级新闻分类数据集」（2018 年 6 月采集，291.4 万条），原始多层级仓库为 `shangshao/toutiao-multilevel-text-classfication-dataset`，本项目通过 `hailiang-wang/toutiao-multilevel-text-classfication-dataset` 镜像获取。该数据集并非今日头条/字节跳动官方发布，许可状态不明确，仅用于技术研究。

感谢数据采集者与整理者公开发布这份数据；感谢 Google 的 `bert-base-chinese` 和 HFL 的 `RBT3` 作为底座模型。

---

## 八、变更记录

| 日期 | 变更 |
| --- | --- |
| 2026-11-10 | 初版：核查来源链路、许可状态，明确「不随仓库分发」与发布声明口径 |

---

维护者：`Hmr (Jianlin Hao)`
联系方式：`18286875887@163.com`
