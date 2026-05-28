import torch
import matplotlib.pyplot as plt
from torch import nn
from flash_attention_softmax_n import softmax_n
from scipy.stats import ks_2samp
import seaborn as sns  # For density plot overlay
from scipy.special import rel_entr  # For KL divergence calculation
import numpy as np

def kl_divergence(p, q):
    """
    Calculate the Kullback-Leibler (KL) divergence between two distributions p and q.
    """
    return np.sum(rel_entr(p, q))

def apply_selection_function(attn_weights, selection_func, tau_init=1.0, tau_delta=0.1, iter_count=0, temp=1.0, query_states=None):
    """
    Apply a selection function to adjust attention weights based on the specified method.
    """
    if selection_func == 'gumbel':
        tau = tau_init + (iter_count * tau_delta)
        gumbel_score = nn.functional.gumbel_softmax(attn_weights, tau=tau, hard=False, dim=-1)
        return gumbel_score.to(attn_weights.dtype)
    elif selection_func == 'TaylorV1':
        taylor_softmax_v1 = TaylorSoftmaxV1(dim=-1, n=4).to(attn_weights.device)
        return taylor_softmax_v1(attn_weights).to(attn_weights.dtype)
    elif selection_func == 'TaylorV3':
        taylor_softmax_v3 = TaylorSoftmaxV3(dim=-1, n=4).to(attn_weights.device)
        return taylor_softmax_v3(attn_weights).to(attn_weights.dtype)
    elif selection_func == 'temp':
        return (nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32) / temp).to(attn_weights.dtype)
    elif selection_func == 'one-softmax':
        return softmax_n(attn_weights, n=1, dim=-1, dtype=torch.float32)
    else:
        return nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(attn_weights.dtype)


input_file = "attn_layer_0.pt"
tensor_file_path = f"Vis/ALFRED/{input_file}"
data = torch.load(tensor_file_path)

attn_weights = data["attn_weights"]

# Ensure all attn_weights are above 0.1
attn_weights = torch.clamp(attn_weights, min=0.5)

softmax_attn = apply_selection_function(attn_weights, "softmax")
n_softmax_attn = apply_selection_function(attn_weights, "one-softmax")


softmax_sum = softmax_attn.sum(dim=2).to(torch.float32)
n_softmax_sum = n_softmax_attn.sum(dim=2).to(torch.float32)

top_scores_softmax = torch.topk(softmax_sum, k=int(softmax_sum.shape[-1] * 0.1), dim=-1).values
top_scores_n_softmax = torch.topk(n_softmax_sum, k=int(n_softmax_sum.shape[-1] * 0.1), dim=-1).values


softmax_flat = softmax_sum.flatten().cpu().numpy()
top_scores_softmax_flat = top_scores_softmax.flatten().cpu().numpy()
n_softmax_flat = n_softmax_sum.flatten().cpu().numpy()
top_scores_n_softmax_flat = top_scores_n_softmax.flatten().cpu().numpy()


fig, axs = plt.subplots(2, 2, figsize=(18, 12))

# Plot 1: softmax_sum distribution with density curve and log scale
sns.histplot(softmax_flat, bins=100, kde=True, ax=axs[0, 0], log_scale=(False, True))
axs[0, 0].set_title("Log-scale Distribution of softmax_attn sum [B, H, Lk]")
axs[0, 0].set_xlabel("Value")
axs[0, 0].set_ylabel("Density")

# Plot 2: top_scores_softmax distribution with density curve and log scale
sns.histplot(top_scores_softmax_flat, bins=100, kde=True, ax=axs[0, 1], log_scale=(False, True))
axs[0, 1].set_title("Log-scale Top-scored softmax_attn sum [B, H, Lk']")
axs[0, 1].set_xlabel("Value")
axs[0, 1].set_ylabel("Density")

# Plot 3: n_softmax_sum distribution with density curve and log scale
sns.histplot(n_softmax_flat, bins=100, kde=True, ax=axs[1, 0], log_scale=(False, True))
axs[1, 0].set_title("Log-scale Distribution of n_softmax_attn sum ")
axs[1, 0].set_xlabel("Value")
axs[1, 0].set_ylabel("Density")

# Plot 4: top_scores_n_softmax distribution with density curve and log scale
sns.histplot(top_scores_n_softmax_flat, bins=100, kde=True, ax=axs[1, 1], log_scale=(False, True))
axs[1, 1].set_title("Log-scale Top-scored n_softmax_attn sum ")
axs[1, 1].set_xlabel("Value")
axs[1, 1].set_ylabel("Density")

# Final adjustments and save the figure
fig.tight_layout()
save_name = "attn_weights_distribution_log_scale"
fig.savefig(f"test/figures/M/{save_name}.png", bbox_inches='tight', pad_inches=0, dpi=350, transparent=True)
plt.show()


# Resize top_scores to match the shape of softmax distribution
top_scores_softmax_flat = np.resize(top_scores_softmax_flat, softmax_flat.shape)
top_scores_n_softmax_flat = np.resize(top_scores_n_softmax_flat, n_softmax_flat.shape)

# Normalize distributions before computing KL divergence
softmax_flat /= np.sum(softmax_flat)
top_scores_softmax_flat /= np.sum(top_scores_softmax_flat)
n_softmax_flat /= np.sum(n_softmax_flat)
top_scores_n_softmax_flat /= np.sum(top_scores_n_softmax_flat)

# Compute KL divergence for each comparison
kl_softmax_vs_top = kl_divergence(softmax_flat, top_scores_softmax_flat)
kl_n_softmax_vs_top = kl_divergence(n_softmax_flat, top_scores_n_softmax_flat)

# Print which KL divergence difference is larger
if kl_softmax_vs_top > kl_n_softmax_vs_top:
    print(f"kl_softmax_vs_top > kl_n_softmax_vs_top, Largest KL divergence: softmax vs. top_scores_softmax with value {kl_softmax_vs_top}")
else:
    print(f"kl_softmax_vs_top < kl_n_softmax_vs_top, Largest KL divergence: n_softmax vs. top_scores_n_softmax with value {kl_n_softmax_vs_top}")

# # KS test to compare distributions and find largest difference
# ks_softmax_vs_top = ks_2samp(softmax_flat, top_scores_softmax_flat).statistic
# ks_n_softmax_vs_top = ks_2samp(n_softmax_flat, top_scores_n_softmax_flat).statistic

# # Print which KS difference is larger
# if ks_softmax_vs_top > ks_n_softmax_vs_top:
#     print(f"ks_softmax_vs_top > ks_n_softmax_vs_top, Largest KS difference: softmax vs. top_scores_softmax with value {ks_softmax_vs_top}")
# else:
#     print(f"ks_softmax_vs_top < ks_n_softmax_vs_top, Largest KS difference: n_softmax vs. top_scores_n_softmax with value {ks_n_softmax_vs_top}")
