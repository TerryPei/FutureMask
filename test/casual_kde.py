import os
import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional

def _make_causal_mask(
    bsz: int,
    tgt_len: int,
    past_key_values_length: int,
    dtype: torch.dtype,
    device: torch.device,
    mode: str = "original",
    image_position: Optional[torch.Tensor] = None,
    image_patch_size: int = 576,
):
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)

    if mode == "original":
        mask_cond = torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond[:, None] >= mask_cond[None, :], 0)

    elif mode in ["future", "future_v2v", "future_v2t"]:
        text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))
        if image_position is not None:
            img_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
            for pos in image_position:
                img_mask[pos:pos + image_patch_size] = True
            is_img = img_mask
            is_txt = ~img_mask
            indices = torch.arange(tgt_len, device=device)
            for i in indices:
                if is_img[i]:
                    row_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
                    row_mask[:i + 1] = True
                    if mode == "future":
                        row_mask[:] = True
                    elif mode == "future_v2t":
                        row_mask[is_img & (indices > i)] = True
                    elif mode == "future_v2v":
                        row_mask[is_txt & (indices > i)] = True
                    text_causal_mask[i] = row_mask
                else:
                    text_causal_mask[i, :] = indices <= i
        else:
            text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))
        mask.masked_fill_(text_causal_mask, 0)

    else:
        raise ValueError(f"Unknown mode '{mode}'.")

    mask = mask.to(dtype)
    if past_key_values_length > 0:
        left_padding = torch.zeros((tgt_len, past_key_values_length), dtype=dtype, device=device)
        mask = torch.cat([left_padding, mask], dim=-1)

    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

# === Load logits ===
data_path = "/mnt/afs/intern/huangtao3/xiaohuan/CSP/Vis/CharacterOrder/attn_layer_0.pt"
data = torch.load(data_path)

attn_logits = data["attn_weights"]  # [B, H, Q, K]
image_position = data.get("image_position", None)
recent_size = data["recent_size"]

device = attn_logits.device
bsz, nhead, Q_len, K_len = attn_logits.shape
dtype = attn_logits.dtype

# === Visualization config ===
modes = ["original", "future", "future_v2v", "future_v2t"]
latex_labels = {
    "original": r"$M^{c}$",
    "future": r"$M^{f}$",
    "future_v2v": r"$M^{v2v}$",
    "future_v2t": r"$M^{v2t}$",
}

colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
linestyles = ["solid", "dashed", "dashdot", "dotted"]
output_path = "/mnt/afs/intern/huangtao3/xiaohuan/CSP/test/figures/Casual_KDE/kde_softmax_full.png"

sns.set(style="whitegrid")
plt.figure(figsize=(12, 10), dpi=300)  # ← 拉高图像纵向尺寸
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 30,
    "axes.labelsize": 25,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 20,
    "figure.titlesize": 35,
})

# === Loop over each mask mode
for idx, mode in enumerate(modes):
    mask = _make_causal_mask(
        bsz=bsz,
        tgt_len=Q_len,
        past_key_values_length=0,
        dtype=dtype,
        device=device,
        mode=mode,
        image_position=image_position,
        image_patch_size=576
    )

    # Apply mask + softmax
    masked_logits = attn_logits + mask
    attn_softmax = torch.softmax(masked_logits, dim=-1)  # [B, H, Q, K]

    # Use full attention map
    attn_sum = attn_softmax.sum(0).sum(0)  # [Q, K]

    # Optional: Print entropy for full map
    entropy = -(attn_softmax * attn_softmax.clamp(min=1e-9).log()).sum(-1)  # [B, H, Q]
    avg_entropy = entropy.mean().item()
    print(f"[{mode}] ⬛ full attention avg entropy: {avg_entropy:.4f}")

    # Plot
    values = attn_sum.flatten().to(torch.float32).cpu().numpy()
    values = values[values > 0]
    sns.kdeplot(
        values,
        label=latex_labels[mode],  # 使用 LaTeX 图例名称
        fill=True,
        alpha=0.1,
        linewidth=2,
        linestyle=linestyles[idx],
        color=colors[idx],
        clip=(-0.01, 0.03),
    )


# === Final plot settings
plt.title("KDE of Distribution Gaps")
plt.xlabel("Attention Scores")
plt.ylabel("Density")
plt.xlim(0.01, 0.03)
plt.ylim(0, 120)
plt.xticks(np.arange(-0.005, 0.025, 0.005))
plt.legend(title=r"Mask Mode", title_fontsize=28, fontsize=24)  # ← 修改字体
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.12)
# Save
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches=None, transparent=True)
plt.show()
