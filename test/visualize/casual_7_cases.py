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
    mask = torch.full((tgt_len, tgt_len), -1000000, device=device)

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

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
from typing import Optional

def apply_merge(attn_scores: torch.Tensor, image_position: torch.Tensor, image_patch_size: int = 576, merge_kernel_size: int = 4, mode: str = "max"):
    bsz, num_heads, q_len, kv_len = attn_scores.shape
    if q_len == 1 or image_position is None or image_position.shape[0] == 0:
        return attn_scores

    attn_scores = attn_scores.clone()
    flat = attn_scores.view(bsz * num_heads, q_len, kv_len)

    for pos in image_position:
        start = pos.item()
        end = start + image_patch_size
        for q in range(start, end):
            if q >= kv_len - 1:
                continue

            future_start = q + 1
            future_end = end
            future_len = future_end - future_start
            if future_len < merge_kernel_size:
                continue

            raw_scores = flat[:, q, future_start:future_end]  # [B*H, L]
            valid_mask = raw_scores > -1e-7
            if valid_mask.sum(dim=-1).min() < merge_kernel_size:
                continue

            future_scores = raw_scores.masked_fill(~valid_mask, 0).unsqueeze(1)
            if mode == "max":
                pooled = F.max_pool1d(future_scores, kernel_size=merge_kernel_size, stride=1)
            else:
                pooled = F.avg_pool1d(future_scores, kernel_size=merge_kernel_size, stride=1)

            pooled_sum = pooled.sum(dim=-1).squeeze(1).view(bsz, num_heads)
            # attn_scores[:, :, q, q] += pooled_sum
            attn_scores[:, :, q, :q+1] += pooled_sum.unsqueeze(-1)

            attn_scores[:, :, q, future_start:future_end] = float('-inf')

    return attn_scores

def simulate_attention_with_4_mask_modes():
    device = torch.device('cpu')
    dtype = torch.float32
    bsz = 1
    img_len = 576
    txt_len = 32
    tgt_len = img_len + txt_len
    image_position = torch.tensor([0])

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

    attn_scores = torch.full((bsz, 1, tgt_len, tgt_len), 1.0, device=device, dtype=dtype)
    # attn_scores[:, :, :img_len, :] = 1.0

    save_dir = "/mnt/afs/intern/huangtao3/xiaohuan/CSP/test/visualize/figs"
    os.makedirs(save_dir, exist_ok=True)

    def save_mask_plot(mat, title, fname):
        mat = mat.clone()
        # mat[torch.isinf(mat)] = -1e7
        plt.figure(figsize=(8, 8))
        plt.imshow(mat.cpu(), cmap='viridis', aspect='auto')
        plt.colorbar()
        plt.title(title)
        plt.xlabel("Key pos")
        plt.ylabel("Query pos")
        plt.savefig(os.path.join(save_dir, fname))
        plt.close()

    for mode in modes:
        save_mask_plot(masks[mode], f"Mask: {mode}", f"mask_{mode}.png")
        premerge = attn_scores + masks[mode].unsqueeze(0).unsqueeze(0)
        save_mask_plot(premerge.squeeze(0).squeeze(0), f"Logits before softmax: {mode}", f"attn_before_{mode}.png")

    for mode in ["future", "future_v2v", "future_v2t"]:
        premerge = attn_scores + masks[mode].unsqueeze(0).unsqueeze(0)
        merged_logits = apply_merge(premerge.clone(), image_position, image_patch_size=576, merge_kernel_size=4, mode="max")
        # attn_weights = F.softmax(merged_logits, dim=-1)
        attn_weights = merged_logits
        save_mask_plot(attn_weights.squeeze(0).squeeze(0), f"Merged Attention Map ({mode})", f"merged_attn_{mode}_kernel.png")

    print("✅ Saved all attention maps to", save_dir)

simulate_attention_with_4_mask_modes()

