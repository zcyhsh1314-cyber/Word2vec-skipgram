import torch
import numpy as np

def get_negative_sampling_weights(vocab_obj, vocab_size):
    freqs = np.zeros(vocab_size)
    for i in range(vocab_size):
        word = vocab_obj.idx_to_word[i]
        freqs[i] = vocab_obj.word_counts.get(word, 1)
    # 使用 P(w)^0.75 平滑分布
    prob = freqs**0.75
    return torch.from_numpy(prob / np.sum(prob))