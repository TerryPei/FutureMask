import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

# Generate random attention weights (B, H, Lq, Lk)
B, H, Lq, Lk = 4, 8, 64, 64
attn_weights = torch.randn(B, H, Lq, Lk)

# Apply softmax and n-softmax functions
softmax_attn = torch.nn.functional.softmax(attn_weights, dim=-1)  # Regular softmax
n_softmax_attn = torch.nn.functional.softmax(attn_weights, dim=-1) / 2  # Emulating "n-softmax" as scaled softmax

# Summed along Lq dimension for both softmax and n-softmax
softmax_sum = softmax_attn.sum(dim=2).to(torch.float32)
n_softmax_sum = n_softmax_attn.sum(dim=2).to(torch.float32)

# Select top scores for both softmax and n-softmax
top_scores_softmax = torch.topk(softmax_sum, k=int(softmax_sum.shape[-1] * 0.5), dim=-1).values
top_scores_n_softmax = torch.topk(n_softmax_sum, k=int(n_softmax_sum.shape[-1] * 0.5), dim=-1).values

# Flatten tensors for plotting
softmax_flat = softmax_sum.flatten().cpu().numpy()
top_scores_softmax_flat = top_scores_softmax.flatten().cpu().numpy()
n_softmax_flat = n_softmax_sum.flatten().cpu().numpy()
top_scores_n_softmax_flat = top_scores_n_softmax.flatten().cpu().numpy()

# Plot distributions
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
axs[1, 0].set_title("Log-scale Distribution of n_softmax_attn sum [B, H, Lk]")
axs[1, 0].set_xlabel("Value")
axs[1, 0].set_ylabel("Density")

# Plot 4: top_scores_n_softmax distribution with density curve and log scale
sns.histplot(top_scores_n_softmax_flat, bins=100, kde=True, ax=axs[1, 1], log_scale=(False, True))
axs[1, 1].set_title("Log-scale Top-scored n_softmax_attn sum [B, H, Lk']")
axs[1, 1].set_xlabel("Value")
axs[1, 1].set_ylabel("Density")

# Final adjustments and save the figure
fig.tight_layout()
save_name = "attn_weights_distribution_log_scale_random"
fig.savefig(f"test/figures/M/{save_name}.png", bbox_inches='tight', pad_inches=0, dpi=350, transparent=True)
plt.show()

# KS test to compare distributions and find largest difference
ks_softmax_vs_top = ks_2samp(softmax_flat, top_scores_softmax_flat).statistic
ks_n_softmax_vs_top = ks_2samp(n_softmax_flat, top_scores_n_softmax_flat).statistic

# Print which KS difference is larger
if ks_softmax_vs_top > ks_n_softmax_vs_top:
    print(f"Largest KS difference: softmax vs. top_scores_softmax with value {ks_softmax_vs_top}")
else:
    print(f"Largest KS difference: n_softmax vs. top_scores_n_softmax with value {ks_n_softmax_vs_top}")
