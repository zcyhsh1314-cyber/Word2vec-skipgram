import numpy as np

def save_matrix(matrix, path="embeddings.npy"):
    np.save(path, matrix)
    print(f"训练矩阵已保存至: {path}")