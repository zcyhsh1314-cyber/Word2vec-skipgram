import torch
import os
from torch.utils.data import DataLoader

# 从你的 utils 包中导入修改后的函数
from utils.text8_loader import download_text8, load_text8
from utils.vocab import Vocab
from utils.negative_sampling import get_negative_sampling_weights
from utils.dataset import Word2VecDataset
from utils.plot_loss import plot_training_loss
from utils.visualize import plot_embeddings
from utils.save_embeddings import save_matrix
from utils.similarity import get_similarity
from model import SkipGramModel
from train import run_training
from utils.save_utils import save_all_results


def main():
    # --- 1. 配置参数 ---
    CFG = {
        "url": "http://mattmahoney.net/dc/text8.zip",
        "data_folder": "data",
        "zip_name": "text8.zip",
        "vocab_size": 10000,
        "embed_size": 128,
        "batch_size": 1024,  # 你的 5060 显卡可以轻松处理这个量级
        "lr": 0.001,
        "epochs": 2,
        "checkpoints_dir": "models/checkpoints",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

    # 拼接完整的 zip 路径
    zip_path = os.path.join(CFG["data_folder"], CFG["zip_name"])

    print(f"🚀 任务启动 | 运行设备: {CFG['device']}")

    # --- 2. 数据准备 (使用你新写的 loader) ---
    # 第一步：确保数据已下载
    download_text8(CFG["url"], CFG["data_folder"])

    # 第二步：加载并分词 (返回 list of words)
    words = load_text8(zip_path)

    # --- 3. 构建词表与索引 ---
    v_obj = Vocab(words, CFG["vocab_size"])
    # 将文本转换为索引序列
    indexed_data = [v_obj.word_to_idx.get(w, v_obj.word_to_idx['<UNK>']) for w in words]

    # --- 4. 负采样与数据管道 ---
    neg_w = get_negative_sampling_weights(v_obj, CFG["vocab_size"])
    dataset = Word2VecDataset(indexed_data, neg_w)
    loader = DataLoader(dataset, batch_size=CFG["batch_size"], shuffle=True)

    # --- 5. 模型初始化与训练 ---
    model = SkipGramModel(CFG["vocab_size"], CFG["embed_size"]).to(CFG["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])

    print("\n开始模型训练...")
    losses = run_training(
        model,
        loader,
        optimizer,
        CFG["device"],
        save_dir=CFG["checkpoints_dir"],  # 传入保存路径
        epochs=CFG["epochs"]
    )

    # --- 6. 后处理与分析 ---
    # --- 3. 调用分块函数进行保存 ---
    # 只需要传入训练好的 model 和构建好的 v_obj
    final_matrix = save_all_results(model, v_obj, save_dir="results")
    # 训练循环结束后
    from utils.model_io import save_checkpoint
    save_checkpoint(model, optimizer, epoch=1)
    # 提取训练矩阵
    matrix = model.in_embed.weight.detach().cpu().numpy()

    # 可视化损失曲线
    plot_training_loss(losses)

    # t-SNE 降维可视化
    plot_embeddings(matrix, v_obj.idx_to_word)

    # 保存词向量矩阵
    save_matrix(matrix, "text8_embeddings.npy")
    # 使用返回的矩阵直接画图

    plot_embeddings(final_matrix, v_obj.idx_to_word)
    # 验证效果：搜索相似词
    test_word = "computer"
    if test_word in v_obj.word_to_idx:
        print(f"\n🔍 与 '{test_word}' 最接近的词:")
        sims = get_similarity(test_word, matrix, v_obj)
        for word, score in sims:
            print(f" - {word}: {score:.4f}")


if __name__ == "__main__":
    main()