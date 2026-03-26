import torch
import os


def run_training(model, dataloader, optimizer, device, save_dir="checkpoints", epochs=1):
    loss_history = []
    model.train()

    # 确保保存检查点的文件夹存在
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for epoch in range(epochs):
        total_loss = 0
        for i, (c, p, n) in enumerate(dataloader):
            c, p, n = c.to(device), p.to(device), n.to(device)

            optimizer.zero_grad()
            loss = model(c, p, n)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if i % 1000 == 0:
                print(f"Epoch {epoch + 1}/{epochs} | Step {i} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)

        # --- 新增：保存当前轮次的模型权重 ---
        checkpoint_name = f"word2vec_epoch_{epoch + 1}.pth"
        checkpoint_path = os.path.join(save_dir, checkpoint_name)

        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, checkpoint_path)

        print(f"✅ 第 {epoch + 1} 轮训练完成，进度已存档至: {checkpoint_path}")

    return loss_history