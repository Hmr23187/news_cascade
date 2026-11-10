"""语料读取与 Dataset：读切分后的制表符文件（标签<TAB>文本，多标签逗号分隔）。

本模块只负责读文件与切标签，预处理交给调用方：词级模型走 TextPreprocessor，
字级模型走 clean_text_for_bert。单标签用 load_corpus，多标签训练用 tokenize_corpus_multilabel。
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from common.preprocess import clean_text_for_bert


def load_corpus(corpus_file: str | Path) -> list[tuple[set[str], str]]:
    """读取语料文件，返回 [(标签集合, 文本), ...]。

    返回 set 而非单个字符串以支持多标签，单标签样本的 set 只有一个元素。
    此处只做字级清洗（去 HTML / emoji / 控制字符），不做分词；需要词级输入的模型自行调用 TextPreprocessor。
    """
    with open(corpus_file, encoding='utf-8') as file_obj:
        content = file_obj.read()

    corpus = []
    for lineno, line in enumerate(content.splitlines(), start=1):
        line = line.rstrip('\n')
        if not line.strip():
            continue
        parts = line.split('\t', maxsplit=1)
        if len(parts) != 2:
            print(f'  [跳过] 第 {lineno} 行格式不对，没有制表符分隔：{line[:50]}')
            continue
        label_str, text = parts
        labels = {x.strip() for x in label_str.split(',') if x.strip()}
        text = clean_text_for_bert(text)
        if not text or not labels:
            continue
        corpus.append((labels, text))

    return corpus


def tokenize_corpus_multilabel(corpus_file: str | Path, tokenizer, label2id: dict,
                               max_len: int = 32, max_samples: int = 0,
                               batch_size: int = 2000, log_every: int = 500_000
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                          list[set[str]]]:
    """流式读语料，返回预切好的 (input_ids, attention_mask, labels, y_true)。

    labels 为 multi-hot，配合 BCEWithLogitsLoss；数据集约 39% 多标签，单标签训练会惩罚
    另一个正确标签，与多标签 Top-N 口径不符。预先切好避免 Windows spawn 下 worker
    pickle 整份数据集，逐行读使峰值内存约 580 MB。max_samples 取前 N 行（已固定种子打乱）。

    Args:
        corpus_file: 制表符分隔的语料，每行「标签,标签\\t标题」。
        tokenizer: HuggingFace 分词器。
        label2id: 类别名到编号的映射。
        max_len: 截断与补齐的长度。
        max_samples: 最多读取的样本数，0 表示全量。
        batch_size: 每次分词缓冲的条数。
        log_every: 每处理多少条打印一次进度。

    Returns:
        (input_ids, attention_mask, multi-hot labels, 原始标签集合列表)。
    """
    num_labels = len(label2id)
    ids_parts, mask_parts, label_parts = [], [], []
    y_true: list[set[str]] = []

    buf_texts: list[str] = []
    buf_labels: list[set[str]] = []

    def flush() -> None:
        """把缓冲区里的一批文本切成定长张量。"""
        enc = tokenizer(
            buf_texts,
            padding='max_length',
            max_length=max_len,
            truncation=True,
            return_tensors='np',
        )
        ids_parts.append(enc['input_ids'].astype(np.int32))
        mask_parts.append(enc['attention_mask'].astype(np.uint8))
        multi_hot = np.zeros((len(buf_texts), num_labels), dtype=bool)
        for row, names in enumerate(buf_labels):
            for name in names:
                col = label2id.get(name)
                if col is not None:
                    multi_hot[row, col] = True
        label_parts.append(multi_hot)
        buf_texts.clear()
        buf_labels.clear()

    n_seen = 0
    with open(corpus_file, encoding='utf-8') as file_obj:
        for line in file_obj:
            if max_samples and len(y_true) >= max_samples:
                break
            parts = line.rstrip('\n').split('\t', maxsplit=1)
            if len(parts) != 2:
                continue
            names = {x.strip() for x in parts[0].split(',')
                     if x.strip() in label2id}
            if not names:
                continue
            text = clean_text_for_bert(parts[1])
            if not text:
                continue
            buf_texts.append(text)
            buf_labels.append(names)
            y_true.append(names)
            n_seen += 1
            if len(buf_texts) >= batch_size:
                flush()
            if n_seen % log_every == 0:
                print(f'      切了 {n_seen:,} 条 ...')

    if buf_texts:
        flush()

    return (np.concatenate(ids_parts), np.concatenate(mask_parts),
            np.concatenate(label_parts), y_true)


class BertDataset(Dataset):
    """BERT 系模型使用的 Dataset。

    标签以类别编号返回，编号由调用方传入的 label2id 决定，顺序必须与
    data/L1_labels.txt 的行号一致，否则训练与推理的标签对不上。
    """

    def __init__(self, corpus, tokenizer, label2id: dict, max_len: int = 32):
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, index: int) -> dict:
        labels, text = self.corpus[index]
        inputs = self.tokenizer(
            text,
            padding='max_length',
            max_length=self.max_len,
            truncation=True,
            return_tensors='pt',
        )
        # 多标签样本取第一个标签作为单标签训练目标，会损失约 39% 样本的信息；
        # 真正的多标签训练应使用 sigmoid + BCE，各维度独立判断。
        label_id = self.label2id[min(labels)] if labels else 0
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'label': torch.tensor(label_id, dtype=torch.int64),
        }


def load_label_list(label_file: str | Path) -> list[str]:
    """读取类别清单；行号即类别编号，顺序不可变。"""
    with open(label_file, encoding='utf-8') as file_obj:
        return [line.strip() for line in file_obj if line.strip()]
