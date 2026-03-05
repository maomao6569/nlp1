import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import re
import os
import numpy as np


class DependencyDataset(Dataset):
    """
    CONLL-U格式数据集加载器
    """

    def __init__(self, file_path, max_len=150, word_cutoff=1, pos_cutoff=1):
        """
        初始化数据集

        参数:
            file_path: CONLL-U文件路径
            max_len: 最大句子长度
            word_cutoff: 词语出现次数低于此值将被视为UNK
            pos_cutoff: POS标签出现次数低于此值将被视为UNK
        """
        self.file_path = file_path
        self.max_len = max_len
        self.words = defaultdict(int)
        self.pos_tags = defaultdict(int)
        self.dep_rels = defaultdict(int)
        self.samples = []

        # 处理多词token的正则表达式
        multiword_pattern = re.compile(r'^\d+-\d+$')

        # 解析CONLL-U文件
        self._parse_conllu_file(multiword_pattern)

        # 构建词汇表
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        for word, count in self.words.items():
            if count >= word_cutoff:
                self.word2idx[word] = len(self.word2idx)
        self.vocab_size = len(self.word2idx)

        # 构建POS标签表
        self.pos2idx = {'<PAD>': 0, '<UNK>': 1}
        for pos, count in self.pos_tags.items():
            if count >= pos_cutoff:
                self.pos2idx[pos] = len(self.pos2idx)
        self.pos_size = len(self.pos2idx)

        # 构建依存关系标签表
        self.deprel2idx = {}
        for rel in self.dep_rels:
            if rel not in self.deprel2idx:
                self.deprel2idx[rel] = len(self.deprel2idx)
        self.deprel_size = len(self.deprel2idx)

        print(f"数据加载完成: {len(self.samples)} 句子")
        print(f"词汇表大小: {self.vocab_size}")
        print(f"POS标签种类: {self.pos_size}")
        print(f"依存关系种类: {self.deprel_size}")

    def _parse_conllu_file(self, multiword_pattern):
        """解析CONLL-U文件"""
        current_sentence = []
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                # 跳过注释行和空行
                if line.startswith('#') or not line:
                    continue

                # 句子结束标记
                if line.strip() == '' or line.strip() == 'end':
                    if current_sentence:
                        self._process_sentence(current_sentence)
                        current_sentence = []
                    continue

                # 解析token行
                parts = line.split('\t')
                if len(parts) < 10:
                    continue

                # 跳过多词token和空节点
                token_id = parts[0]
                if multiword_pattern.match(token_id) or '.' in token_id or '-' in token_id:
                    continue

                # 提取token信息
                word = parts[1]
                lemma = parts[2] if len(parts) > 2 else ''
                pos = parts[3] if len(parts) > 3 else 'X'
                head = parts[6] if len(parts) > 6 else '0'
                deprel = parts[7] if len(parts) > 7 else 'dep'

                # 处理根节点
                if head == '_' or not head.isdigit():
                    head = 0
                else:
                    head = int(head)
                    if head == -1:
                        head = 0

                # 更新词频统计
                self.words[word] += 1
                self.pos_tags[pos] += 1
                self.dep_rels[deprel] += 1

                # 添加到当前句子
                current_sentence.append({
                    'id': len(current_sentence) + 1,
                    'word': word,
                    'lemma': lemma,
                    'pos': pos,
                    'head': head,
                    'deprel': deprel
                })

            # 处理最后一个句子
            if current_sentence:
                self._process_sentence(current_sentence)

    def _process_sentence(self, sentence):
        """处理单个句子"""
        # 过滤超过最大长度的句子
        if len(sentence) > self.max_len:
            return

        # 添加根节点
        root_token = {
            'id': 0,
            'word': '<ROOT>',
            'lemma': '<ROOT>',
            'pos': 'ROOT',
            'head': -1,
            'deprel': 'root'
        }
        sentence = [root_token] + sentence

        # 更新head索引（因为有新加的根节点）
        for token in sentence[1:]:
            if token['head'] > 0:
                token['head'] += 1
            else:
                token['head'] = 0  # 所有句子都有一个根节点

        # 添加到数据集
        self.samples.append(sentence)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sentence = self.samples[idx]
        n = len(sentence)

        words = []
        poses = []
        heads = []
        deprels = []

        for token in sentence:
            word = token['word']
            pos = token['pos']

            # 处理未知词和未知POS标签
            word_idx = self.word2idx.get(word, self.word2idx['<UNK>'])
            pos_idx = self.pos2idx.get(pos, self.pos2idx['<UNK>'])
            deprel_idx = self.deprel2idx[token['deprel']]

            words.append(word_idx)
            poses.append(pos_idx)
            heads.append(token['head'])
            deprels.append(deprel_idx)

        # 转换为PyTorch张量
        words = torch.tensor(words, dtype=torch.long)
        poses = torch.tensor(poses, dtype=torch.long)
        heads = torch.tensor(heads, dtype=torch.long)
        deprels = torch.tensor(deprels, dtype=torch.long)

        return words, poses, heads, deprels

    def create_dataloader(self, batch_size=32, shuffle=True):
        """创建数据加载器"""
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=self.collate_fn, pin_memory=True)

    def collate_fn(self, batch):
        """批处理函数，处理不同长度的序列"""
        batch = list(zip(*batch))
        words_batch, pos_batch, head_batch, deprel_batch = batch

        # 获取批次中的最大长度
        lengths = [len(words) for words in words_batch]
        max_len = max(lengths)

        # 初始化填充后的张量
        padded_words = torch.zeros(len(words_batch), max_len, dtype=torch.long)
        padded_pos = torch.zeros(len(pos_batch), max_len, dtype=torch.long)
        padded_heads = torch.zeros(len(head_batch), max_len, dtype=torch.long)
        padded_deprels = torch.zeros(len(deprel_batch), max_len, dtype=torch.long)
        mask = torch.zeros(len(words_batch), max_len, dtype=torch.bool)

        # 填充序列
        for i, (words, pos, head, deprel) in enumerate(zip(words_batch, pos_batch, head_batch, deprel_batch)):
            padded_words[i, :lengths[i]] = words
            padded_pos[i, :lengths[i]] = pos
            padded_heads[i, :lengths[i]] = head
            padded_deprels[i, :lengths[i]] = deprel
            mask[i, :lengths[i]] = 1

        return {
            'words': padded_words,
            'pos': padded_pos,
            'heads': padded_heads,
            'deprels': padded_deprels,
            'lengths': torch.tensor(lengths, dtype=torch.long),
            'mask': mask
        }


def analyze_dataset_distribution(dataset):
    """分析数据集的分布情况"""
    print("\n数据集统计分析:")

    # 句子长度分布
    sentence_lengths = [len(sentence) for sentence in dataset.samples]
    print(f"平均句子长度: {np.mean(sentence_lengths):.2f} ± {np.std(sentence_lengths):.2f}")
    print(f"最短句子长度: {min(sentence_lengths)}")
    print(f"最长句子长度: {max(sentence_lengths)}")

    # 依存关系分布
    deprel_counter = defaultdict(int)
    for sentence in dataset.samples:
        for token in sentence:
            deprel_counter[token['deprel']] += 1

    # 取前10个最常见的依存关系
    sorted_deprels = sorted(deprel_counter.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\n常见依存关系 (前10):")
    for deprel, count in sorted_deprels:
        print(f"{deprel}: {count} ({count / sum(deprel_counter.values()) * 100:.1f}%)")

    # POS标签分布
    pos_counter = defaultdict(int)
    for sentence in dataset.samples:
        for token in sentence:
            pos_counter[token['pos']] += 1

    # 取前10个最常见的POS标签
    sorted_pos = sorted(pos_counter.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\n常见POS标签 (前10):")
    for pos, count in sorted_pos:
        print(f"{pos}: {count} ({count / sum(pos_counter.values()) * 100:.1f}%)")


# 使用示例
if __name__ == "__main__":
    # 替换为你的CONLL-U文件路径
    dataset_path = r"E:/datasets/CONLL-U"

    # 加载数据集
    print(f"加载数据集: {dataset_path}")
    dataset = DependencyDataset(dataset_path)

    # 分析数据集分布
    analyze_dataset_distribution(dataset)

    # 创建数据加载器
    dataloader = dataset.create_dataloader(batch_size=2, shuffle=True)