# Word2vec-skipgram
# 🧠 Word2Vec 从零实现（Skip-Gram + Negative Sampling）

## 📌 项目简介

本项目基于 **PyTorch** 从零实现经典的 **Word2Vec** 模型，采用 **Skip-Gram + Negative Sampling** 方法训练词向量，使词向量能够表示词语之间的语义关系。

本项目完整实现了 Word2Vec 的训练流程，包括：

* 文本预处理
* 词表构建（Vocabulary）
* Skip-Gram 训练样本生成
* Negative Sampling 负采样
* 神经网络训练（支持 GPU）
* 训练损失可视化
* 词向量降维可视化（t-SNE）
* 词向量与模型参数保存

---

## 🧩 模型原理

### 1️⃣ Skip-Gram 模型

Skip-Gram 模型的目标是：
**给定中心词，预测其上下文词。**

概率模型表示为：

[
P(w_o | w_c) = \frac{\exp(u_o^T v_c)}{\sum_{w \in V} \exp(u_w^T v_c)}
]

其中：

* ( v_c )：中心词向量
* ( u_o )：上下文词向量
* ( V )：词汇表

---

### 2️⃣ Negative Sampling（负采样）

为了避免 Softmax 计算量过大，引入负采样方法，将多分类问题转化为二分类问题：

损失函数为：

[
L = - \log \sigma(u_o^T v_c) - \sum_{k=1}^{K} \log \sigma(-u_k^T v_c)
]

其中：

* 正样本：真实上下文词
* 负样本：随机采样得到的词
* (K)：负采样数量

---

## 📂 数据集

实验使用文本语料（如 text8 数据集或其他文本数据），
通过滑动窗口生成 Skip-Gram 训练样本 `(center_word, context_word)`。

---

## 🚀 运行方法

### 1️⃣ 安装依赖

```bash
pip install torch numpy matplotlib scikit-learn
```

### 2️⃣ 开始训练

```bash
python main.py
```

训练完成后程序会：

* 输出训练损失曲线
* 保存词向量
* 保存模型参数
* 生成词向量可视化图

---

## 📊 实验结果

### Figure 1 — 训练损失曲线

随着训练进行，Loss 不断下降，说明模型逐渐收敛。

![Figure\_1](Figure_1.png)

---

### Figure 2 — 词向量 t-SNE 可视化

对前 100 个高频词进行降维，可观察到语义相近的词在向量空间中聚集在一起。

![Figure\_2](Figure_2.png)

---

## 🔍 相似词示例

训练完成后，可以使用余弦相似度寻找相似词，例如：

```
king → queen prince monarch throne
france → paris germany italy spain
computer → software hardware system machine
```

说明词向量能够捕捉一定的语义关系。

---

## 🏗️ 项目结构

```
word2vec/
│
├── main.py                # 主程序
├── train.py               # 训练过程
├── model.py               # Skip-Gram 模型
│
├── utils/
│   ├── dataset.py         # 数据处理
│   ├── vocab.py           # 词表构建
│   ├── negative_sampling.py
│   ├── visualize.py       # t-SNE 可视化
│   └── plot_loss.py       # Loss 曲线
│
├── Figure_1.png           # Loss 曲线图
├── Figure_2.png           # 词向量可视化
└── README.md
```

---

## 💾 输出文件

训练完成后会生成：

* `word_vectors.pt` —— 输入词向量矩阵
* `output_vectors.pt` —— 输出词向量矩阵
* `word2vec_model.pt` —— 模型参数
* Loss 曲线图
* t-SNE 可视化图

---

## 📈 实验总结

本项目从零实现了 Word2Vec 的 Skip-Gram + Negative Sampling 模型，
实验结果表明：

1. 训练损失随迭代下降，模型能够收敛
2. 词向量在降维后呈现明显聚类结构
3. 语义相近的词在向量空间中距离较近
4. 模型能够学习一定的语义关系

---

## 📚 参考文献

1. Mikolov, T., et al. Efficient Estimation of Word Representations in Vector Space, 2013.
2. PyTorch 官方文档

---

## ⭐ 项目说明

本项目为 Word2Vec 原理与实现的练习项目，实现了从数据处理到模型训练再到可视化的完整流程。

```
```
