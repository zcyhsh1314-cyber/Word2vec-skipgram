import matplotlib.pyplot as plt

def plot_training_loss(loss_list):
    plt.figure(figsize=(10, 5))
    plt.plot(loss_list)
    plt.title("Word2Vec Training Loss")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.show()