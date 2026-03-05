import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from dataloader import analyze_dataset_distribution

data_path = r"E:/datasets/CONLL-U"

# 依存解析模型
class DependencyParser(nn.Module):
    def __init__(self, vocab_size, pos_size, embed_dim=100, hidden_dim=200, deprel_size=20):
        super(DependencyParser, self).__init__()
        self.word_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(pos_size, embed_dim // 2)

        self.lstm = nn.LSTM(embed_dim + embed_dim // 2, hidden_dim,
                            bidirectional=True, num_layers=2, batch_first=True)

        self.head_predictor = nn.Linear(2 * hidden_dim, hidden_dim)
        self.deprel_predictor = nn.Linear(2 * hidden_dim, deprel_size)

        self.arc_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, words, poses):
        word_emb = self.word_embed(words)
        pos_emb = self.pos_embed(poses)
        combined = torch.cat([word_emb, pos_emb], dim=-1)

        lstm_out, _ = self.lstm(combined)

        # 头部预测
        head_logits = self.head_predictor(lstm_out)

        # 依存关系预测
        deprel_logits = self.deprel_predictor(lstm_out)

        # 边分数计算
        batch_size, seq_len, feat_dim = lstm_out.shape
        all_pairs = []
        for i in range(seq_len):
            for j in range(seq_len):
                if i != j:  # 跳过自环
                    pair_feat = torch.cat([lstm_out[:, i], lsts_out[:, j]], dim=-1)
                    all_pairs.append(pair_feat.unsqueeze(1))

        all_pairs = torch.cat(all_pairs, dim=1)
        arc_scores = self.arc_mlp(all_pairs).view(batch_size, seq_len, seq_len)

        return head_logits, deprel_logits, arc_scores


# 训练函数
def train_model(model, dataloader, epochs=10):
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

    for epoch in range(epochs):
        total_loss = 0
        for words, poses, heads, deprels in dataloader:
            optimizer.zero_grad()

            # 前向传播
            head_logits, deprel_logits, _ = model(words, poses)

            # 计算损失
            head_loss = loss_fn(head_logits.view(-1, head_logits.size(-1)),
                                heads.view(-1))
            deprel_loss = loss_fn(deprel_logits.view(-1, deprel_logits.size(-1)),
                                  deprels.view(-1))
            loss = head_loss + deprel_loss

            # 反向传播
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}")



if __name__ == "__main__":
    # 准备数据
    dataset = analyze_dataset_distribution(data_path)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 初始化模型
    model = DependencyParser(
        vocab_size=len(dataset.vocab),
        pos_size=len(dataset.pos_tags),
        deprel_size=len(dataset.dep_rels)
    )

    # 训练模型
    train_model(model, dataloader, epochs=10)
