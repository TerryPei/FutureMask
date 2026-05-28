import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Optional
import os

# def _make_causal_mask(
#     bsz: int,
#     tgt_len: int,
#     past_key_values_length: int,
#     dtype: torch.dtype,
#     device: torch.device,
#     image_position: Optional[torch.Tensor] = None,
#     image_patch_size: int = 576
# ):
#     mask = torch.full((tgt_len, tgt_len), -1e4, device=device)

#     if image_position is None:
#         mask_cond = torch.arange(mask.size(-1), device=device)
#         mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
#     else:
#         text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))

#         img_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
#         for pos in image_position:
#             img_mask[pos:pos + image_patch_size] = True

#         for i in range(tgt_len):
#             if img_mask[i]:
#                 text_causal_mask[i, :] = True
#             else:
#                 text_causal_mask[i, :] = torch.arange(tgt_len, device=device) <= i

#         mask.masked_fill_(text_causal_mask, 0)

#     mask = mask.to(dtype)

#     if past_key_values_length > 0:
#         left = torch.zeros((tgt_len, past_key_values_length), dtype=dtype, device=device)
#         mask = torch.cat([left, mask], dim=-1)

#     return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

# def _make_causal_mask(
#     bsz: int,
#     tgt_len: int,
#     past_key_values_length: int,
#     dtype: torch.dtype,
#     device: torch.device,
#     image_position: Optional[torch.Tensor] = None,
#     image_patch_size: int = 576,
#     image_trim_future: bool = False,  # ✅ 新增 flag
# ):
#     """
#     Make causal mask used for bi-directional self-attention.
#     If image_position is provided, masks only text tokens, allowing image tokens to attend globally.
#     If image_trim_future=True, image rows will trim future image tokens but retain text tokens.
#     """
#     mask = torch.full((tgt_len, tgt_len), 1e-6, device=device)

#     if image_position is None:
#         # Normal causal mask
#         mask_cond = torch.arange(mask.size(-1), device=device)
#         mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)

#     else:
#         text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))

#         img_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
#         for pos in image_position:
#             img_mask[pos:pos + image_patch_size] = True

#         # For each query token (row)
#         for i in range(tgt_len):
#             if img_mask[i]:  # Image token row
#                 if image_trim_future:
#                     # ✅ trim upper triangle in image-to-image region
#                     row_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
#                     for pos in image_position:
#                         img_start = pos
#                         img_end = pos + image_patch_size
#                         row_mask[img_start:i + 1] = True  # allow past image tokens only

#                     row_mask[~img_mask] = True  # ✅ always allow text tokens
#                     text_causal_mask[i] = row_mask
#                 else:
#                     text_causal_mask[i, :] = True  # fully global
#             else:
#                 # text token: standard causal
#                 text_causal_mask[i, :] = torch.arange(tgt_len, device=device) <= i

#         mask.masked_fill_(text_causal_mask, 0)

#     mask = mask.to(dtype)

#     if past_key_values_length > 0:
#         left = torch.zeros((tgt_len, past_key_values_length), dtype=dtype, device=device)
#         mask = torch.cat([left, mask], dim=-1)

#     return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

def _make_causal_mask(
    bsz: int,
    tgt_len: int,
    past_key_values_length: int,
    dtype: torch.dtype,
    device: torch.device,
    mode: str = "original",  # 👈 控制分支
    image_position: Optional[torch.Tensor] = None,
    image_patch_size: int = 576,
):
    """
    Make causal mask.

    mode:
        - "original" -> standard lower-triangle causal mask (pure text)
        - "future"   -> text causal + image future-trimmed (image-to-image no future, text-to-image allowed)
    """
    mask = torch.full((tgt_len, tgt_len), 1e-4, device=device)

    if mode == "original":
        # ======= Pure original causal mask =======
        mask_cond = torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond[:, None] >= mask_cond[None, :], 0)

    elif mode == "future":
        # ======= Multimodal causal mask (always trim image future) =======
        text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))

        if image_position is not None:
            img_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
            for pos in image_position:
                img_mask[pos:pos + image_patch_size] = True

            for i in range(tgt_len):
                if img_mask[i]:  # Image token row
                    # Always trim future image tokens
                    row_mask = torch.zeros((tgt_len,), dtype=torch.bool, device=device)
                    for pos in image_position:
                        img_start = pos
                        img_end = pos + image_patch_size
                        row_mask[img_start:i + 1] = True  # allow past image tokens only
                    row_mask[~img_mask] = True  # always allow text tokens
                    text_causal_mask[i] = row_mask
                else:
                    # Text token: standard causal
                    text_causal_mask[i, :] = torch.arange(tgt_len, device=device) <= i
        else:
            # 没有 image_position，当纯 text causal 处理
            text_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device))

        mask.masked_fill_(text_causal_mask, 0)

    else:
        raise ValueError(f"Unknown mode '{mode}'. Must be 'original' or 'future'.")

    mask = mask.to(dtype)

    if past_key_values_length > 0:
        left_padding = torch.zeros((tgt_len, past_key_values_length), dtype=dtype, device=device)
        mask = torch.cat([left_padding, mask], dim=-1)

    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def simulate_attention_with_mask():
    device = torch.device('cpu')
    dtype = torch.float32
    bsz = 1
    img_len = 576
    txt_len = 32
    tgt_len = img_len + txt_len

    # === Step 1: 构造原始 causal mask（无 image_position） ===
    original_mask = _make_causal_mask(bsz, tgt_len, 0, dtype, device, mode="original", image_position=None).squeeze(0).squeeze(0)

    # === Step 2: 构造 image global causal mask（加 image_position）===
    image_position = torch.tensor([0])
    modified_mask = _make_causal_mask(bsz, tgt_len, 0, dtype, device, mode="future", image_position=image_position).squeeze(0).squeeze(0)

    # === Step 3: 人工构造 attn score ===
    attn_scores = torch.full((bsz, 1, tgt_len, tgt_len), 0.1, device=device, dtype=dtype)
    attn_scores[:, :, :img_len, :] = 1.0

    # === Step 4: 加上 mask 并做 softmax ===
    final_attn = attn_scores + modified_mask.unsqueeze(0).unsqueeze(0)
    attn_weights = F.softmax(final_attn, dim=-1).squeeze(0).squeeze(0)

    # === Step 5: 可视化 ===
    save_dir = "/mnt/afs/intern/huangtao3/xiaohuan/CSP/test/visualize/figs"
    os.makedirs(save_dir, exist_ok=True)

    def save_mask_plot(mat, title, fname):
        mat = mat.clone()
        mat[torch.isinf(mat)] = -1e4  # 把 -inf 替换为合理值
        plt.figure(figsize=(8, 8))
        plt.imshow(mat.cpu(), cmap='viridis', aspect='auto')
        plt.colorbar()
        plt.title(title)
        plt.xlabel("Key pos")
        plt.ylabel("Query pos")
        plt.savefig(os.path.join(save_dir, fname))
        plt.close()


    save_mask_plot(original_mask, "Original Causal Mask (strict)", "causal_mask_original.png")
    save_mask_plot(modified_mask, "Modified Causal Mask (image global)", "causal_mask_modified.png")

    # 可视化最终的 attention map
    plt.figure(figsize=(8, 8))
    plt.imshow(attn_weights.detach().cpu(), cmap='viridis', aspect='auto')
    plt.colorbar()
    plt.title("Final Attention Map (after modified causal + init)")
    plt.xlabel("Key positions")
    plt.ylabel("Query positions")
    plt.savefig(os.path.join(save_dir, "final_attn_after_mask.png"))
    plt.close()

    print("✅ Saved 3 images:")
    print(f"  - {save_dir}/causal_mask_original.png")
    print(f"  - {save_dir}/causal_mask_modified.png")
    print(f"  - {save_dir}/final_attn_after_mask.png")


simulate_attention_with_mask()
