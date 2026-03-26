import torch


def get_similarity(word, matrix, vocab_obj, top_n=5):
    if word not in vocab_obj.word_to_idx:
        return []
    idx = vocab_obj.word_to_idx[word]
    vec = torch.from_numpy(matrix[idx])
    mat = torch.from_numpy(matrix)

    # 余弦相似度
    cos_sim = torch.mv(mat, vec) / (torch.norm(mat, dim=1) * torch.norm(vec) + 1e-9)
    top_indices = torch.topk(cos_sim, top_n + 1).indices[1:]
    return [(vocab_obj.idx_to_word[i.item()], cos_sim[i].item()) for i in top_indices]