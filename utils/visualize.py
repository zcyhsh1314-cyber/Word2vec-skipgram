import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_embeddings(matrix, idx_to_word, top_k=100):
    tsne = TSNE(n_components=2, random_state=42)
    vectors_2d = tsne.fit_transform(matrix[:top_k])
    plt.figure(figsize=(10, 8))
    for i in range(top_k):
        plt.scatter(vectors_2d[i, 0], vectors_2d[i, 1])
        plt.annotate(idx_to_word[i], (vectors_2d[i, 0], vectors_2d[i, 1]))
    plt.show()