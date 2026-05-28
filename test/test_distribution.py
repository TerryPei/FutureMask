import torch
from torch import nn
import matplotlib.pyplot as plt


tau_init=1.0
tau_delta=0.01
itr_count=0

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
            # Q = torch.rand(self.H, self.L, self.D)  # Query 矩阵
            # K = torch.rand(self.L, self.D)          # Key 矩阵
            # V = torch.rand(self.L, self.D)          # Value 矩阵
            Q = torch.rand(self.L, self.D)  # Query 矩阵
            K = torch.rand(self.L, self.D)          # Key 矩阵
            V = torch.rand(self.L, self.D)          # Value 矩阵
            # Q = torch.rand(self.H, self.L, self.D)  # Query 矩阵
            # K = torch.rand(self.H, self.L, self.D)          # Key 矩阵
            # V = torch.rand(self.H, self.L, self.D)          # Value 矩阵
            data.append((Q, K, V))

        return data

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]

# Attention 输出计算函数
def compute_attention_output(Q, K, V): # [L, D] [k, D], [k, D]
    # 模拟简单的注意力机制的计算：Q @ K @ V
    # attn_weights = Q @ K.transpose(-1, -2)  # 注意力得分 [H, 50, 1] <- [H, 50, 8] [H, 1, 8].T
    # attn_weights = Q @ K.transpose(-1, -2)  # 注意力得分 [L, k] <- [L, D] [k, D].T
    attn_weights = torch.matmul(Q, K.transpose(-1, -2)) / 1
    # attn_weights = nn.functional.softmax(attn_weights, dim=-1) # add will cause error
    # attn_output = torch.einsum('lk,kd->ld', attn_weights, V)  # 最后乘以 V for (self.H, self.L, self.D) with (self.L, self.D)

    attn_output = torch.matmul(attn_weights, V)
    # print(f"Tau Init: {tau_init}")
    # print(f"Itr Count: {itr_count}")
    # print(f"Tau Delta: {tau_delta}")
    # print(f"Attn Output, Tau = tau_init + (itr_count * tau_delta), hard=False, dim=-1: {attn_output, tau=tau_init + 
    # (itr_count * tau_delta)}")
    # exit(0)
    # attn_output = torch.einsum('hlk,hkd->hld', attn_weights, V)  # 最后乘以 V for (self.H, self.L, self.D)
    attn_output = nn.functional.gumbel_softmax(
    attn_output, tau=tau_init + (itr_count * tau_delta), hard=False, dim=-1
    )
    return attn_output

# 比较原始与压缩后 Attention 输出的分布
def compare_distributions(out_original, out_compressed):

    original_flat = out_original.flatten()
    compressed_flat = out_compressed.flatten()
    
    plt.figure(figsize=(10, 5))
    plt.hist(original_flat, bins=50, alpha=0.5, label='Original Output')
    plt.hist(compressed_flat, bins=50, alpha=0.5, label='Compressed Output')
    plt.title('Comparison of Attention Output Distributions')
    plt.legend()
    plt.show()


def test_attention_compression():

    num_samples = 32  
    B, H, L, D = 10, 5, 50, 8  
    k = 1  # 压缩后的 k 维度 (k << L)


    dataset = AttentionDataset(num_samples, B, H, L, D)

    # 随机选择一个样本进行测试
    for i in range(num_samples):
        Q, K, V = dataset[i]

        # 计算原始 Attention 输出
        attn_out_original = compute_attention_output(Q, K, V)
        print(attn_out_original.shape)

        K = K.transpose(-1, -2)
        # Q = Q.view(H, L*D)
        # K = K.transpose(-1, -2).view(H, L*D)
        # V = V.view(H, L*D)
        K_compressed, V_transformed = compress_K_and_transform_V(Q, K, V, k)
        K_compressed = K_compressed.transpose(-1, -2)

        # print(Q.shape, K_compressed.shape, V_transformed.shape) # [B, H, L] ,[H, L], [H, L] (5, 50, 8) (1, 8) (1, 8)
        attn_out_compressed = compute_attention_output(Q, K_compressed, V_transformed)


        compare_distributions(attn_out_original, attn_out_compressed)
        break

# 运行测试
test_attention_compression()
