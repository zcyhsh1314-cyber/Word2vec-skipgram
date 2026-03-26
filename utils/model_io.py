import torch
import os


def save_checkpoint(model, optimizer, epoch, path="models/"):
    if not os.path.exists(path):
        os.makedirs(path)

    file_path = os.path.join(path, f"word2vec_epoch_{epoch}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, file_path)
    print(f"⭐ 模型已保存至: {file_path}")