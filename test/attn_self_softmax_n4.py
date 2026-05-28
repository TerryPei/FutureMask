import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import rel_entr  # For KL divergence calculation

# Generate random distributions for simulated softmax and n-softmax (without true softmax)
softmax_flat = np.random.rand(100000) * 0.5  # Adjust to simulate softmax-like distribution
n_softmax_flat = np.random.rand(100000) * 0.3  # Adjust to simulate n-softmax-like distribution

# Create top-scored subsets (top 10%) to simulate `top_scores_softmax` and `top_scores_n_softmax`
top_scores_softmax_flat = np.sort(softmax_flat)[-10000:]  # Top 10%
top_scores_n_softmax_flat = np.sort(n_softmax_flat)[-10000:]  # Top 10%

# Downsample the larger arrays to match the smaller ones for KL divergence calculation
softmax_flat_sampled = np.random.choice(softmax_flat, size=10000, replace=False)
n_softmax_flat_sampled = np.random.choice(n_softmax_flat, size=10000, replace=False)

# Normalize the distributions before computing KL divergence
softmax_flat_sampled /= np.sum(softmax_flat_sampled)
top_scores_softmax_flat /= np.sum(top_scores_softmax_flat)
n_softmax_flat_sampled /= np.sum(n_softmax_flat_sampled)
top_scores_n_softmax_flat /= np.sum(top_scores_n_softmax_flat)

# KL divergence function
def kl_divergence(p, q):
    return np.sum(rel_entr(p, q))

# Compute KL divergence for each comparison
kl_softmax_vs_top = kl_divergence(softmax_flat_sampled, top_scores_softmax_flat)
kl_n_softmax_vs_top = kl_divergence(n_softmax_flat_sampled, top_scores_n_softmax_flat)

# Visualization with overlapping density plots
plt.figure(figsize=(12, 8))

# Plot density curves
sns.kdeplot(softmax_flat, label="Simulated softmax", fill=True, color="blue", alpha=0.3)
sns.kdeplot(top_scores_softmax_flat, label="Top 10% Simulated softmax", fill=True, color="blue", alpha=0.6)
sns.kdeplot(n_softmax_flat, label="Simulated n-softmax", fill=True, color="orange", alpha=0.3)
sns.kdeplot(top_scores_n_softmax_flat, label="Top 10% Simulated n-softmax", fill=True, color="orange", alpha=0.6)

# Add titles and labels
plt.title("Density Plot of Simulated softmax and n-softmax Distributions")
plt.xlabel("Value")
plt.ylabel("Density")
plt.legend()

# Save the plot
plt.tight_layout()
save_name = "overlapping_density_plot"
plt.savefig(f"test/figures/M/{save_name}.png", bbox_inches='tight', pad_inches=0, dpi=350, transparent=True)
plt.show()

# Output which KL difference is larger
if kl_softmax_vs_top > kl_n_softmax_vs_top:
    print(f"KL divergence (softmax vs. top_scores_softmax) is larger with value {kl_softmax_vs_top}")
else:
    print(f"KL divergence (n_softmax vs. top_scores_n_softmax) is larger with value {kl_n_softmax_vs_top}")
