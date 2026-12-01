import re
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
NUM_RE = re.compile(r"\d+")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    text = text.lower()
    text = URL_RE.sub(" url ", text)
    text = NUM_RE.sub(" num ", text)
    return TOKEN_RE.findall(text)


class Vocab:
    def __init__(self, token_lists, min_freq=1):
        counter = Counter(tok for toks in token_lists for tok in toks)
        words = [w for w, c in counter.most_common() if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len):
        ids = [self.stoi.get(t, 1) for t in tokens[:max_len]]
        ids += [0] * (max_len - len(ids))
        return ids


class SMSDataset(Dataset):
    def __init__(self, df, vocab, max_len):
        self.texts = df["text"].tolist()
        self.labels = df["label_id"].astype(int).tolist()
        self.ids = [vocab.encode(tokenize(t), max_len) for t in self.texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return (torch.tensor(self.ids[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))


class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, num_filters=100,
                 kernel_sizes=(3, 4, 5), dropout=0.5, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        feats = [torch.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(feats, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden_dim=128, dropout=0.5, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        pooled = torch.cat([out.max(dim=1).values, out.mean(dim=1)], dim=1)
        return self.fc(self.dropout(pooled))


def build_model(name, vocab_size, args):
    if name == "cnn":
        return TextCNN(vocab_size, emb_dim=args.emb_dim,
                       num_filters=args.num_filters, dropout=args.dropout)
    if name == "lstm":
        return BiLSTM(vocab_size, emb_dim=args.emb_dim,
                      hidden_dim=args.hidden_dim, dropout=args.dropout)
    raise ValueError("unknown model: " + name)