import torch
from torch.utils.data import Dataset
import random

class Word2VecDataset(Dataset):
    def __init__(self, data, neg_weights, window_size=5, num_neg=5):
        self.data = data
        self.neg_weights = neg_weights
        self.window_size = window_size
        self.num_neg = num_neg

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        center = self.data[idx]
        start = max(0, idx - self.window_size)
        end = min(len(self.data), idx + self.window_size + 1)
        context_idxs = [i for i in range(start, end) if i != idx]
        pos = self.data[random.choice(context_idxs)]
        neg = torch.multinomial(self.neg_weights, self.num_neg, replacement=True)
        return center, pos, neg