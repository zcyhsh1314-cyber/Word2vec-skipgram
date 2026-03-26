import torch
import numpy as np
import os


def save_all_results(model, vocab_obj, save_dir="out"):
    """
    一键保存：模型权重、训练好的词向量矩阵、以及可读文本
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 1. 保存模型完整状态 (用于断点续传或推理)
    model_path = os.path.join(save_dir, "word2vec_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"✅ 模型权重已保存: {model_path}")

    # 2. 提取并保存词向量矩阵 (用于下游数据分析)
    # 我们通常取 in_embed 的权重
    matrix = model.in_embed.weight.detach().cpu().numpy()
    matrix_path = os.path.join(save_dir, "embeddings.npy")
    np.save(matrix_path, matrix)
    print(f"✅ 词向量矩阵已保存: {matrix_path}")

    # 3. 保存为可读的 txt (方便你直接打开查看词和向量的对应)
    txt_path = os.path.join(save_dir, "word_vectors.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        for i in range(len(vocab_obj.idx_to_word)):
            word = vocab_obj.idx_to_word[i]
            vector_str = ' '.join(map(str, matrix[i]))
            f.write(f"{word} {vector_str}\n")
    print(f"✅ 可读文本已导出: {txt_path}")

    return matrix  # 返回矩阵方便 main.py 后续做可视化