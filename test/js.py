import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import jensenshannon

# 路径和输出设置
input_dir = "Vis/ALFRED/"
output_dir = "test/figures/JS"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "js_divergence_heatmap.png")  # 确保 output_path 是完整的文件路径

# 存储每层的 self 和 cross 分布
self_distributions = []
cross_distributions = []

# 加载32层的数据
for layer_idx in range(32):
    input_file = f"attn_layer_{layer_idx}.pt"
    tensor_file_path = os.path.join(input_dir, input_file)
    
    # 加载数据
    data = torch.load(tensor_file_path)
    attn_weights = data["attn_weights"]
    recent_size = data["recent_size"]
    query_img_mask = data["query_img_mask"][0, 0]
    key_img_mask = data["key_img_mask"][0, 0]
    
    # 计算 attn_weights_past 并应用掩码
    attn_weights_past = attn_weights[:, :, -recent_size:, :-recent_size].sum(0).sum(0)
    
    # 生成掩码
    self_attn_mask = (query_img_mask & key_img_mask) | (~query_img_mask & ~key_img_mask)
    cross_attn_mask = (query_img_mask & ~key_img_mask) | (~query_img_mask & key_img_mask)
    
    # 计算 self 和 cross 区域的注意力权重分布
    attn_weights_self = (attn_weights_past * self_attn_mask).cpu().to(torch.float32).detach().numpy()
    attn_weights_cross = (attn_weights_past * cross_attn_mask).cpu().to(torch.float32).detach().numpy()
    
    # 归一化 self 和 cross 分布并展平为 1D 数组
    self_distribution = (attn_weights_self / attn_weights_self.sum()).flatten()
    cross_distribution = (attn_weights_cross / attn_weights_cross.sum()).flatten()
    
    self_distributions.append(self_distribution)
    cross_distributions.append(cross_distribution)

# 计算 JS divergence 矩阵
num_layers = 32
divergence_matrix = np.zeros((num_layers * 2, num_layers * 2))

for i in range(num_layers * 2):
    for j in range(num_layers * 2):
        if i < num_layers:
            dist1 = self_distributions[i]
        else:
            dist1 = cross_distributions[i - num_layers]
        
        if j < num_layers:
            dist2 = self_distributions[j]
        else:
            dist2 = cross_distributions[j - num_layers]
        
        # 计算 JS divergence
        divergence_matrix[i, j] = jensenshannon(dist1, dist2) ** 2  # JS divergence 的平方

# 绘制 JS divergence 矩阵的热图
plt.figure(figsize=(15, 12))  # 增加图像大小以适应更大的字体
ax = sns.heatmap(divergence_matrix, cmap="viridis", square=True, 
                 cbar_kws={'label': 'JS Divergence'}, annot=False)
ax.set_xticks(np.arange(0.5, 64.5, 1))
ax.set_yticks(np.arange(0.5, 64.5, 1))
ax.set_xticklabels([f"self_layer_{i}" for i in range(num_layers)] + [f"cross_layer_{i}" for i in range(num_layers)], 
                   rotation=90, fontsize=10)  # 设置更大的字体
ax.set_yticklabels([f"self_layer_{i}" for i in range(num_layers)] + [f"cross_layer_{i}" for i in range(num_layers)], 
                   fontsize=10)  # 设置更大的字体
plt.title("JS Divergence Matrix between Self and Cross Attention Distributions", fontsize=16)  # 更大的标题字体
ax.figure.axes[-1].yaxis.label.set_size(14)  # 调整 colorbar 标签字体大小
ax.figure.axes[-1].tick_params(labelsize=12)  # 调整 colorbar 刻度标签字体大小

# 保存图像到指定输出路径
plt.savefig(output_path, format='png', bbox_inches='tight', transparent=True)
plt.show()
