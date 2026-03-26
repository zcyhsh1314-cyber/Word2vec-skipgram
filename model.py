import torch
import torch.nn as nn


class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_size)
        self.out_embed = nn.Embedding(vocab_size, embed_size)

    def forward(self, center, pos, neg):
        v_c = self.in_embed(center)
        v_p = self.out_embed(pos)
        v_n = self.out_embed(neg)

        pos_loss = nn.functional.logsigmoid(torch.sum(v_c * v_p, dim=1))
        neg_loss = nn.functional.logsigmoid(-torch.bmm(v_n, v_c.unsqueeze(2)).squeeze()).sum(1)
        return -(pos_loss + neg_loss).mean()