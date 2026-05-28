import numpy as np
import matplotlib.pyplot as plt
import torch
# 上述的 compress_K_and_transform_V 函数
def compress_K_and_transform_V(Q, K, V, k):
    # 对 K 进行 SVD 分解
    U, S, Vt = torch.linalg.svd(K, full_matrices=False)
    
    # 保留前 k 个奇异值
    U_k = U[:, :k]  # U_k 是 [L, k]
    S_k = torch.diag(S[:k])  # S_k 是 [k, k]
    
    # 压缩后的 K
    K_compressed = U_k @ S_k  # K_compressed 是 [L, k]
    
    # 对 V 进行相应变换
    V_transformed = Vt[:k, :] @ V  # V_transformed 是 [k, D]，确保与 K_compressed 一致
    
    return K_compressed, V_transformed

# 定义数据集
class AttentionDataset:
    def __init__(self, num_samples, B, H, L, D):
        self.num_samples = num_samples
        self.B = B
        self.H = H
        self.L = L
        self.D = D
        self.data = self.generate_data()

    def generate_data(self):
        # 随机生成 Q, K, V 数据
        data = []
        for _ in range(self.num_samples):
            Q = torch.rand(self.H, self.L, self.D)  # Query 矩阵
            K = torch.rand(self.H, self.L, self.D)          # Key 矩阵
            V = torch.rand(self.H, self.L, self.D)          # Value 矩阵
            data.append((Q, K, V))
        return data

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]

# Attention 输出计算函数
def compute_attention_output(Q, K, V): # [L, D] [k, D], [k, D]
    
    print(Q.shape, K.shape, V.shape) # torch.Size([5, 50, 8]) torch.Size([5, 1, 8]) torch.Size([5, 1, 8])
    # attn_weights = np.einsum('hld,hld->hll', Q, K)
    attn_weights = Q @ K.transpose(-1, -2)  # 注意力得分 [L, k] <- [L, D] [k, D].T
    attn_output = torch.einsum('hlk,hkd->hkd', attn_weights, V)  # 最后乘以 V for (self.H, self.L, self.D)
    return attn_output

# 比较原始与压缩后 Attention 输出的分布
def compare_distributions(out_original, out_compressed, Q, K_compressed):
    # 展平输出数据以便进行比较
    original_flat = out_original.flatten()
    compressed_flat = out_compressed.flatten()
    
    # 获取形状参数 [B, H, L, D] 和 [B, H, K, D]
    B, H, L, D = Q.shape
    _, _, K, _ = K_compressed.shape  # K 是压缩后的维度
    
    # 计算直方图以比较分布
    plt.figure(figsize=(10, 5))
    plt.hist(original_flat, bins=50, alpha=0.5, label=f'Original Output [B={B}, H={H}, L={L}, D={D}]')
    plt.hist(compressed_flat, bins=50, alpha=0.5, label=f'Compressed Output [B={B}, H={H}, K={K}, D={D}]')
    plt.title('Comparison of Attention Output Distributions')
    plt.legend()
    plt.show()


def test_attention_compression():
    # 设置参数
    num_samples = 1  # 数据集样本数
    B, H, L, D = 10, 1, 50, 8  # Q 和 K 的形状参数
    k = 1  # 压缩后的 k 维度 (k << L)
    
    # 创建数据集
    dataset = AttentionDataset(num_samples, B, H, L, D)
    
    # for i in range(num_samples):
    Q, K, V = dataset[0]
    attn_out_original = compute_attention_output(Q, K, V)
    
    Kl, Vl = [], []
    for h in range(H):
        Qh, Kh, Vh = Q[h, :, :], K[h, :, :], V[h, :, :]
        Kh = Kh.transpose(-1, -2)
        K_compressed, V_transformed = compress_K_and_transform_V(Qh, Kh, Vh, k)
        K_compressed = K_compressed.transpose(-1, -2)
        Kl.append(K_compressed)
        Vl.append(V_transformed)
    
    K_compressed = torch.cat([torch.unsqueeze(k, 0) for k in Kl], dim=0)
    V_compressed = torch.cat([torch.unsqueeze(k, 0) for k in Vl], dim=0)
    
    attn_out_compressed = compute_attention_output(Q, K_compressed, V_compressed)
    compare_distributions(attn_out_original, attn_out_compressed, Q, K_compressed)


test_attention_compression()

