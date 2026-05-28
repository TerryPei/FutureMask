import torch
import torch.nn.functional as F
import os
import numpy as np
import matplotlib.pyplot as plt


# Load the saved tensors
input_file = "attn_layer_0.pt"
tensor_file_path = "Vis/ALFRED/{}".format(input_file)
data = torch.load(tensor_file_path)

# Extract loaded data
attn_weights = data["attn_weights"]
recent_size = data["recent_size"]
query_img_mask = data["query_img_mask"]
key_img_mask = data["key_img_mask"]

# Compute attn_weights_past and apply masks to get attn_weights_self and attn_weights_cross

# selection_func = 'one-softmax'

attn_weights_past = attn_weights[:, :, -recent_size:, :-recent_size].sum(0).sum(0)
query_img_mask = query_img_mask[0, 0]
key_img_mask = key_img_mask[0, 0]

# Determine self-attention and cross-attention masks
self_attn_mask = (query_img_mask & key_img_mask) | (~query_img_mask & ~key_img_mask)
cross_attn_mask = (query_img_mask & ~key_img_mask) | (~query_img_mask & key_img_mask)

# Calculate attention weights for self and cross regions
attn_weights_self = attn_weights_past * self_attn_mask
attn_weights_cross = attn_weights_past * cross_attn_mask

# Move tensors to CPU and convert to float32 numpy arrays for plotting
attn_weights_self = attn_weights_self.cpu().to(torch.float32).detach().numpy()
attn_weights_cross = attn_weights_cross.cpu().to(torch.float32).detach().numpy()
attn_weights_past = attn_weights_past.cpu().to(torch.float32).detach().numpy()  # Convert the overall attention

# Set a consistent color range across all plots based on the overall distribution
vmin, vmax = 0, np.percentile(attn_weights_past, 99)

# Set the output directory
output_dir = "test/figures/{}".format(input_file)
os.makedirs(output_dir, exist_ok=True)

# Plot self-attention heatmap with consistent color scale
fig_self, ax_self = plt.subplots(figsize=(13, 10))
heatmap_self = ax_self.imshow(attn_weights_self, cmap="Greens", aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
cbar_self = plt.colorbar(heatmap_self, ax=ax_self)
cbar_self.set_label("Self Attention Weight", fontsize=14)
ax_self.set_title("Self-Attention Weight (Image-Image and Text-Text)", fontsize=16)
ax_self.tick_params(axis='both', labelsize=12)
cbar_self.ax.tick_params(labelsize=12)
output_path_self = os.path.join(output_dir, "heat_self.png")
plt.savefig(output_path_self, format='png', bbox_inches='tight', transparent=True)
print(f"Self-attention figure saved to {output_path_self}")

# Plot cross-attention heatmap with consistent color scale
fig_cross, ax_cross = plt.subplots(figsize=(13, 10))
heatmap_cross = ax_cross.imshow(attn_weights_cross, cmap="Oranges", aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
cbar_cross = plt.colorbar(heatmap_cross, ax=ax_cross)
cbar_cross.set_label("Cross Attention Weight", fontsize=14)
ax_cross.set_title("Cross-Attention Weight (Image-Text and Text-Image)", fontsize=16)
ax_cross.tick_params(axis='both', labelsize=12)
cbar_cross.ax.tick_params(labelsize=12)
output_path_cross = os.path.join(output_dir, "heat_cross.png")
plt.savefig(output_path_cross, format='png', bbox_inches='tight', transparent=True)
print(f"Cross-attention figure saved to {output_path_cross}")

# Plot overall attention heatmap with consistent color scale
fig_combined, ax_combined = plt.subplots(figsize=(13, 10))
heatmap_combined = ax_combined.imshow(attn_weights_past, cmap="coolwarm", aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
cbar_combined = plt.colorbar(heatmap_combined, ax=ax_combined)
cbar_combined.set_label("Overall Attention Weight", fontsize=14)
ax_combined.set_title("Combined Attention Weight (Self vs Cross Regions)", fontsize=16)
ax_combined.tick_params(axis='both', labelsize=12)
cbar_combined.ax.tick_params(labelsize=12)

# Overlay mask boundaries
# Using a white border to separate self and cross regions for better visibility
ax_combined.contour(self_attn_mask.cpu(), levels=[0.5], colors="white", linewidths=1)
ax_combined.contour(cross_attn_mask.cpu(), levels=[0.5], colors="black", linewidths=1)

output_path_combined = os.path.join(output_dir, "heat_combined.png")
plt.savefig(output_path_combined, format='png', bbox_inches='tight', transparent=True)
print(f"Combined attention figure saved to {output_path_combined}")
