import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from torch import nn
from flash_attention_softmax_n import softmax_n

def apply_selection_function(attn_weights, selection_func, tau_init=1.0, tau_delta=0.1, iter_count=0, temp=1.0, query_states=None):
    """
    Apply a selection function to adjust attention weights based on the specified method.
    
    Parameters:
    - attn_weights (Tensor): The attention weights tensor to be transformed.
    - selection_func (str): The selection function to use ('gumbel', 'TaylorV1', 'TaylorV3', 'temp', 'one-softmax').
    - tau_init (float): Initial temperature for Gumbel softmax.
    - tau_delta (float): Delta for temperature adjustment in Gumbel softmax.
    - iter_count (int): Iteration count, used to adjust temperature in Gumbel softmax.
    - temp (float): Temperature for softmax scaling when using 'temp' selection.
    - query_states (Tensor, optional): Query states tensor, used to determine dtype in certain cases.
    
    Returns:
    - Tensor: The adjusted attention weights.
    """
    
    if selection_func == 'gumbel':
        # Apply Gumbel Softmax with dynamic temperature
        tau = tau_init + (iter_count * tau_delta)
        gumbel_score = nn.functional.gumbel_softmax(attn_weights, tau=tau, hard=False, dim=-1)
        return gumbel_score.to(attn_weights.dtype)
    
    elif selection_func == 'TaylorV1':
        # Apply TaylorSoftmaxV1
        taylor_softmax_v1 = TaylorSoftmaxV1(dim=-1, n=4).to(attn_weights.device)
        return taylor_softmax_v1(attn_weights).to(attn_weights.dtype)
    
    elif selection_func == 'TaylorV3':
        # Apply TaylorSoftmaxV3
        taylor_softmax_v3 = TaylorSoftmaxV3(dim=-1, n=4).to(attn_weights.device)
        return taylor_softmax_v3(attn_weights).to(attn_weights.dtype)
    
    elif selection_func == 'temp':
        # Apply scaled softmax with specified temperature
        return (nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32) / temp).to(query_states.dtype)
    
    elif selection_func == 'one-softmax':
        # Apply one-softmax using custom softmax function 'softmax_n'
        return softmax_n(attn_weights, n=1, dim=-1, dtype=torch.float32)
    
    else:
        # Default to standard softmax
        return nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)


# 指定路径
base_path = "Vis/"
# 遍历路径下的所有文件夹
for dataset in os.listdir(base_path):
    # dataset_path = os.path.join(base_path, dataset)
    # input_file = "attn_layer_0.pt"
    # tensor_file_path = "Vis/{}/{}".format(dataset, input_file)

    input_dir = "Vis/{}/".format(dataset)
    output_dir = "test/figures/JS"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "js_divergence_heatmap_{}.png".format(dataset))  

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

        selection_func = 'one-softmax'

        attn_weights = apply_selection_function(attn_weights, selection_func)
        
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
    plt.figure(figsize=(15, 12))
    ax = sns.heatmap(divergence_matrix, cmap="coolwarm", square=True, 
                    cbar_kws={'label': 'JS Divergence'}, annot_kws={"size": 12})

    # 设置横纵坐标标签和字体大小
    labels = [f"self_0", "self_16", "self_32", "cross_16", "cross_32"]
    ax.set_xticks([0.5, 16.5, 32.5, 48.5, 63.5])
    ax.set_yticks([0.5, 16.5, 32.5, 48.5, 63.5])
    ax.set_xticklabels(labels, rotation=0, ha="right", fontsize=30)  # 斜着的字体
    ax.set_yticklabels(labels, rotation=0, fontsize=30)

    # 设置标题字体大小
    plt.title("JS Divergence Matrix", fontsize=40)

    # 保存图像到指定输出路径
    plt.savefig(output_path, format='png', bbox_inches='tight', transparent=True)
    plt.show()
