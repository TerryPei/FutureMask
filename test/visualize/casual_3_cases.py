import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Optional
import os

def _make_causal_mask(
    bsz: int,
    tgt_len: int,
    past_key_values_length: int,
    dtype: torch.dtype,
    device: torch.device,
    mode: str = "original",  # options: original, future, future_v2v, future_v2t
    image_position: Optional[torch.Tensor] = None,
    image_patch_size: int = 576,
):
    """
    Make causal mask.
    mode:
        - "original"    -> (a) standard lower-triangle causal mask (pure text)
        - "future"      -> (b) image can attend to all future, text stays causal
        - "future_v2v"  -> (c) image-to-image future allowed, image-to-text future masked
        - "future_v2t"  -> (d) image-to-text future allowed, image-to-image future masked
    """
    mask = torch.full((tgt_len, tgt_len), 1e-4, device=device)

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
                    row_mask[:i + 1] = True  # allow past (lower triangle)

                    if mode == "future":
                        row_mask[:] = True
                    elif mode == "future_v2v":
                        row_mask[is_img & (indices > i)] = True
                    elif mode == "future_v2t":
                        row_mask[is_txt & (indices > i)] = True

                    text_causal_mask[i] = row_mask
                else:
                    text_causal_mask[i, :] = indices <= i
        else:
            text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))

        mask.masked_fill_(text_causal_mask, 0)

    else:
        raise ValueError(f"Unknown mode '{mode}'. Must be 'original', 'future', 'future_v2v', or 'future_v2t'.")

    mask = mask.to(dtype)

    if past_key_values_length > 0:
        left_padding = torch.zeros((tgt_len, past_key_values_length), dtype=dtype, device=device)
        mask = torch.cat([left_padding, mask], dim=-1)

    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

def simulate_attention_with_4_mask_modes():
    device = torch.device('cpu')
    dtype = torch.float32
    bsz = 1
    img_len = 576
    txt_len = 32
    tgt_len = img_len + txt_len
    image_position = torch.tensor([0])  # image tokens start from 0

    # === All 4 modes ===
    modes = ["original", "future", "future_v2v", "future_v2t"]
    masks = {}

    for mode in modes:
        masks[mode] = _make_causal_mask(
            bsz=bsz,
            tgt_len=tgt_len,
            past_key_values_length=0,
            dtype=dtype,
            device=device,
            mode=mode,
            image_position=image_position
        ).squeeze(0).squeeze(0)

    # === 构造模拟 attention score，所有 mask 使用同一份 ===
    attn_scores = torch.full((bsz, 1, tgt_len, tgt_len), 0.1, device=device, dtype=dtype)
    attn_scores[:, :, :img_len, :] = 1.0

    # === 生成 softmax 后的 attention map，仅对 modified 之一示例 ===
    final_attn = attn_scores + masks["future"].unsqueeze(0).unsqueeze(0)
    attn_weights = F.softmax(final_attn, dim=-1).squeeze(0).squeeze(0)

    # === 可视化保存路径 ===
    save_dir = "/mnt/afs/intern/huangtao3/xiaohuan/CSP/test/visualize/figs"
    os.makedirs(save_dir, exist_ok=True)

    # === 可视化函数 ===
    def save_mask_plot(mat, title, fname):
        mat = mat.clone()
        mat[torch.isinf(mat)] = -1e4  # 替换 -inf 以便显示
        plt.figure(figsize=(8, 8))
        plt.imshow(mat.cpu(), cmap='viridis', aspect='auto')
        plt.colorbar()
        plt.title(title)
        plt.xlabel("Key pos")
        plt.ylabel("Query pos")
        plt.savefig(os.path.join(save_dir, fname))
        plt.close()

    # === 保存 4 个 mask 可视化图 ===
    for mode in modes:
        title = f"Mode: {mode}"
        fname = f"causal_mask_{mode}.png"
        save_mask_plot(masks[mode], title, fname)

    # === 额外保存一个 attention map 可视化 ===
    plt.figure(figsize=(8, 8))
    plt.imshow(attn_weights.detach().cpu(), cmap='viridis', aspect='auto')
    plt.colorbar()
    plt.title("Final Attention Map (after 'future' mask + manual score)")
    plt.xlabel("Key positions")
    plt.ylabel("Query positions")
    plt.savefig(os.path.join(save_dir, "final_attn_after_future_mask.png"))
    plt.close()

    print("✅ Saved:")
    for mode in modes:
        print(f"  - {save_dir}/causal_mask_{mode}.png")
    print(f"  - {save_dir}/final_attn_after_future_mask.png")


simulate_attention_with_4_mask_modes()

