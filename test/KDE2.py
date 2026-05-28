import torch
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from joypy import joyplot
import pandas as pd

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
    dataset_path = os.path.join(base_path, dataset)
    input_file = "attn_layer_0.pt"
    tensor_file_path = "Vis/{}/{}".format(dataset, input_file)
    
# # 加载保存的张量
# input_file = "attn_layer_0.pt"
# tensor_file_path = "Vis/Action/{}".format(input_file)
    data = torch.load(tensor_file_path)

    # 提取加载的数据
    attn_weights = data["attn_weights"]
    recent_size = data["recent_size"]
    query_img_mask = data["query_img_mask"]
    key_img_mask = data["key_img_mask"]
    selection_func = 'one-softmax'

    attn_weights = apply_selection_function(attn_weights, selection_func)

    # 计算 attn_weights_past 并应用掩码以获得 attn_weights_self 和 attn_weights_cross
    attn_weights_past = attn_weights[:, :, -recent_size:, :-recent_size].sum(0).sum(0)
    query_img_mask = query_img_mask[0, 0]
    key_img_mask = key_img_mask[0, 0]

    # 确定自注意力和交叉注意力的掩码
    self_attn_mask = (query_img_mask & key_img_mask) | (~query_img_mask & ~key_img_mask)
    cross_attn_mask = (query_img_mask & ~key_img_mask) | (~query_img_mask & key_img_mask)

    # 计算 self 和 cross 区域的注意力权重
    attn_weights_self = attn_weights_past * self_attn_mask
    attn_weights_cross = attn_weights_past * cross_attn_mask

    # 将张量移动到 CPU 并转换为 float32 的 numpy 数组以便绘图
    attn_weights_self = attn_weights_self.cpu().to(torch.float32).detach().numpy()
    attn_weights_cross = attn_weights_cross.cpu().to(torch.float32).detach().numpy()

    # 创建 DataFrame，以便更轻松地使用多个库进行可视化
    data_self = pd.DataFrame({'Attention Weight': attn_weights_self.flatten(), 'Attention': 'Self'})
    data_cross = pd.DataFrame({'Attention Weight': attn_weights_cross.flatten(), 'Attention': 'Cross'})
    data_combined = pd.concat([data_self, data_cross])

    # 设置绘图风格
    sns.set(style="whitegrid")
    # 设置莫兰迪色系调色板（红色和蓝色）
    morandi_palette = {"Self": "Navy", "Cross": "Red"}  

    # 设置输出目录
    output_dir = "test/figures/KDE_{}/".format(input_file)
    os.makedirs(output_dir, exist_ok=True)

    # 设置全局字体大小
    plt.rc('font', size=20)  # 控制默认文本的大小
    plt.rc('axes', titlesize=30)  # 控制标题字体大小
    plt.rc('axes', labelsize=25)  # 控制坐标轴标签字体大小
    plt.rc('xtick', labelsize=15)  # 控制 x 轴刻度标签字体大小
    plt.rc('ytick', labelsize=15)  # 控制 y 轴刻度标签字体大小
    plt.rc('legend', fontsize=20)  # 控制图例字体大小
    plt.rc('figure', titlesize=35)  # 控制图形标题字体大小

    # KDE Plot
    plt.figure(figsize=(12, 12))
    sns.kdeplot(data=data_combined[data_combined['Attention'] == 'Self'], x='Attention Weight', label='Self',
                common_norm=False, fill=True, alpha=0.6, linewidth=2, color="Navy", clip=(-0.01, 0.03))
    sns.kdeplot(data=data_combined[data_combined['Attention'] == 'Cross'], x='Attention Weight', label='Cross',
                common_norm=False, fill=True, alpha=0.6, linewidth=2, color="Red", clip=(-0.01, 0.03))

    plt.title("Kernel Density Estimation", fontsize=40)
    plt.xlabel("Attention Weights", fontsize=35)
    plt.ylabel("Density", fontsize=35)

    # 缩小 x 轴范围
    plt.xlim(-0.005, 0.02)
    # 设置 x 轴刻度为 0.005 一格
    plt.xticks(np.arange(-0.005, 0.025, 0.005))

    # 设置图例字体大小
    plt.legend(title="Attention", title_fontsize=35, fontsize=35, loc="upper right")

    # 保存图像
    output_path_self = os.path.join(output_dir, "kde_plot_{}.png".format(dataset))
    # output_path_self  = 
    plt.savefig(output_path_self, format='png', bbox_inches='tight', transparent=True)
    plt.show()
