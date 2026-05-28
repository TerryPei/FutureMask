import torch

# 假设 attn_score_cache 的形状为 [B, H, L1, L2]
B, H, L1, L2 = 4, 8, 16, 15  # 例如，B=4, H=8, L1=16, L2=16
attn_score_cache = torch.rand(B, H, L1, L2)  # 随机生成一个 tensor

# 查看初始形状
print("Initial shape:", attn_score_cache.shape)

# 执行 sum(0) -> 形状从 [B, H, L1, L2] 变为 [H, L1, L2]
sum_0 = attn_score_cache.sum(0)
print("Shape after sum(0):", sum_0.shape)

# 执行 sum(1) -> 形状从 [H, L1, L2] 变为 [L1, L2]
sum_1 = sum_0.sum(1)
print("Shape after sum(0).sum(1):", sum_1.shape)
