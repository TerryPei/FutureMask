import torch
import matplotlib.pyplot as plt
from torch import nn
from flash_attention_softmax_n import softmax_n
from scipy.stats import ks_2samp  # For KS test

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


# Load saved tensors
input_file = "attn_layer_0.pt"
tensor_file_path = f"Vis/ALFRED/{input_file}"
data = torch.load(tensor_file_path)

# Extract loaded data
attn_weights = data["attn_weights"]  # [B, H, Lq, Lk]
recent_size = data["recent_size"]
query_img_mask = data["query_img_mask"]
key_img_mask = data["key_img_mask"]

# Apply selection functions and get tensors
softmax_attn = apply_selection_function(attn_weights, "softmax")  # [B, H, Lq, Lk]
n_softmax_attn = apply_selection_function(attn_weights, "one-softmax")  # [B, H, Lq, Lk]

# Summed along Lq dimension for both softmax and n-softmax
softmax_sum = softmax_attn.sum(dim=2).to(torch.float32)
n_softmax_sum = n_softmax_attn.sum(dim=2).to(torch.float32)

# Select top scores for both softmax and n-softmax
top_scores_softmax = torch.topk(softmax_sum, k=int(softmax_sum.shape[-1] * 0.1), dim=-1).values
top_scores_n_softmax = torch.topk(n_softmax_sum, k=int(n_softmax_sum.shape[-1] * 0.1), dim=-1).values

# Plot distributions
fig, axs = plt.subplots(1, 4, figsize=(24, 6))

# Plot 1: softmax_sum distribution
axs[0].hist(softmax_sum.flatten().cpu().numpy(), bins=50, density=True)
axs[0].set_title("Distribution of softmax_attn sum [B, H, Lk]")
axs[0].set_xlabel("Value")
axs[0].set_ylabel("Density")

# Plot 2: top_scores_softmax distribution
axs[1].hist(top_scores_softmax.flatten().cpu().numpy(), bins=50, density=True)
axs[1].set_title("Top-scored softmax_attn sum [B, H, Lk']")
axs[1].set_xlabel("Value")
axs[1].set_ylabel("Density")

# Plot 3: n_softmax_sum distribution
axs[2].hist(n_softmax_sum.flatten().cpu().numpy(), bins=50, density=True)
axs[2].set_title("Distribution of n_softmax_attn sum [B, H, Lk]")
axs[2].set_xlabel("Value")
axs[2].set_ylabel("Density")

# Plot 4: top_scores_n_softmax distribution
axs[3].hist(top_scores_n_softmax.flatten().cpu().numpy(), bins=50, density=True)
axs[3].set_title("Top-scored n_softmax_attn sum [B, H, Lk']")
axs[3].set_xlabel("Value")
axs[3].set_ylabel("Density")

# Final adjustments and save the figure
fig.tight_layout()
save_name = "attn_weights_distribution"
fig.savefig(f"test/figures/M/{save_name}.png", bbox_inches='tight', pad_inches=0, dpi=350, transparent=True)
plt.show()

# KS test to compare distributions and find largest difference
softmax_flat = softmax_sum.flatten().cpu().numpy()
top_scores_softmax_flat = top_scores_softmax.flatten().cpu().numpy()
n_softmax_flat = n_softmax_sum.flatten().cpu().numpy()
top_scores_n_softmax_flat = top_scores_n_softmax.flatten().cpu().numpy()

# Calculate KS differences
ks_softmax_vs_top = ks_2samp(softmax_flat, top_scores_softmax_flat).statistic
ks_n_softmax_vs_top = ks_2samp(n_softmax_flat, top_scores_n_softmax_flat).statistic

# Print which KS difference is larger
if ks_softmax_vs_top > ks_n_softmax_vs_top:
    print(f"ks_softmax_vs_top > ks_n_softmax_vs_top, Largest KS difference: softmax vs. top_scores_softmax with value {ks_softmax_vs_top}")
else:
    print(f"ks_softmax_vs_top < ks_n_softmax_vs_top, Largest KS difference: n_softmax vs. top_scores_n_softmax with value {ks_n_softmax_vs_top}")


