import numpy as np

def compress_K_and_transform_V(Q, K, V, k):
    # 对 K 进行 SVD 分解
    U, S, Vt = np.linalg.svd(K, full_matrices=False)
    
    # 保留前 k 个奇异值
    U_k = U[:, :k]  # U_k 是 [L, k]
    S_k = np.diag(S[:k])  # S_k 是 [k, k]
    
    # 压缩后的 K
    K_compressed = U_k @ S_k  # K_compressed 是 [L, k]
    
    # 对 V 进行相应变换
    V_transformed = Vt[:k, :] @ V  # V_transformed 是 [k, D]，确保与 K_compressed 一致
    
    # 计算 A_compressed = Q @ K_compressed
    A_compressed = Q @ K_compressed
    
    return K_compressed, V_transformed, A_compressed

# 示例
B, H, L, D = 1, 1, 8, 2  # Q 和 K 的形状参数
k = 2  # 压缩后的 k 维度 (k << L)

Q = np.random.rand(B, H, L)  # 假设查询矩阵 Q
K = np.random.rand(L, L)     # 假设键矩阵 K
V = np.random.rand(L, D)     # 假设值矩阵 V

# 调用函数进行压缩
K_compressed, V_transformed, A_compressed = compress_K_and_transform_V(Q, K, V, k)

# 输出结果
print("Compressed K':\n", K_compressed)
print("Transformed V':\n", V_transformed)
print("Compressed A' (Q @ K'):\n", A_compressed)

# 验证压缩后的 A' 与 V 的乘积是否与原始 A 保持相似分布
out_original = np.einsum('bhl,ld->bhd', Q @ K, V)
out_compressed = np.einsum('bhl,kd->bhd', A_compressed, V_transformed)

print("Original (Q @ K) @ V output:\n", out_original)
print("Compressed (Q @ K') @ V' output:\n", out_compressed)
