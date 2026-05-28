import torch
import torch.nn.functional as F

class TokenProcessor:
    def __init__(self, hh_ratio=0.1, recent_ratio=0.1, k_seq_dim=2, image_position=None):
        self.hh_ratio = hh_ratio
        self.recent_ratio = recent_ratio
        self.k_seq_dim = k_seq_dim
        self.image_position = image_position if image_position is not None else torch.tensor([0])
        self.hh_score = None
        self.cache_size = None
        self.hh_size = 4
        self.recent_size = 512
        self.image_save_ratio = None

    def _update_hh_score(self, attn_weights):
        # 根据 attn_weights.sum(0).sum(1) 计算 hh_score
        self.hh_score = attn_weights.sum(0).sum(1)  # shape [total_seq_len, total_seq_len]

    def __call__(self, past_key_values, attn_weights):


        k_cache, v_cache = past_key_values[0], past_key_values[1]
        # attn_weights = attn_weights[:, :, :-self.recent_size, :-self.recent_size]
        # print("attn_score_cache.shape: ", attn_score_cache.shape)  # torch.Size([1, 32, 3098, 3098]) Shape: [batch_size, num_heads, seq_len, seq_len]

        if self.hh_ratio is not None and attn_weights.shape[-2] > 1:
            self.hh_size = int(attn_weights.shape[-1] * self.hh_ratio) # Top-N
            self.recent_size = int(attn_weights.shape[-1] * self.recent_ratio) # Rec-M
            self.cache_size = self.hh_size + self.recent_size
            self.image_save_ratio = self.hh_ratio

        # self._update_hh_score(attn_weights)

        if past_key_values is None:
            return None

        seq_len = k_cache.size(self.k_seq_dim)

        if seq_len <= self.cache_size:
            return past_key_values

        _, _, _, D = k_cache.shape  # [bsz, num_heads, seq_len, head_dim]
        B, H, Lq, Lk = attn_weights.shape

        # only-image selection
        image_position = self.image_position.clone()

        for i in range(self.image_position.shape[0]):
            image_position[i] = image_position[i] + 575 * i

        img_mask = torch.full((Lk,), 0)

        for i in range(self.image_position.shape[0]):
            img_mask[image_position[i]:image_position[i] + 576] = 1

        img_mask = img_mask.to(device=attn_weights.device, dtype=torch.bool)
        
        recent_size = 512
        img_mask_k = img_mask[:-recent_size].view(1, 1, -1).expand(B, H, -1)

        attn_weights_sum = attn_weights[:, :, :, :-recent_size].sum(dim=2)#[:, :, :-recent_size] # [B, H, Lk]
        # attn_weights_sum = attn_weights.sum(0).sum(2)

        img_attn_weights_sum = attn_weights_sum.masked_select(img_mask_k).view(B, H, -1).squeeze(0) # [1, 32, 3004]
        txt_attn_weights_sum = attn_weights_sum.masked_select(~img_mask_k).view(B, H, -1).squeeze(0) # [1, 32, 92]
        print(img_attn_weights_sum.shape, txt_attn_weights_sum.shape)
        # exit(0)
        img_norm = F.normalize(img_attn_weights_sum, p=2, dim=0)  # shape [32, 3004]
        txt_norm = F.normalize(txt_attn_weights_sum, p=2, dim=0)  # shape [32, 92]

        sim = torch.matmul(img_norm.T, txt_norm)  # [3004, 92]
        
        # x = self.layer_idx / self.num_layers
        # k = 10
        # # 衰减
        # lambda_ratio = 0.5 * (1 - 1 / (1 + math.exp(-k * (x - 0.5))))
        # top_k_img = int(lambda_ratio * img_norm.shape[-1])
        top_k_img = 90
        top_k_txt = 90

        txt_top_scores, txt_indices = torch.topk(torch.sum(sim, dim=0), top_k_txt)
        img_top_scores, img_indices = torch.topk(torch.sum(sim, dim=1), top_k_img)

        img_mask_k = img_mask[:-recent_size].view(1, 1, -1, 1).expand(B, H, -1, D)

        k_cache_img = k_cache[:, :, :-recent_size, :].masked_select(img_mask_k).view(B, H, -1, D) # [1, 32, 3004, 128]
        k_cache_txt = k_cache[:, :, :-recent_size, :].masked_select(~img_mask_k).view(B, H, -1, D) # [1, 32, 92, 128]

        v_cache_img = v_cache[:, :, :-recent_size, :].masked_select(img_mask_k).view(B, H, -1, D) # [1, 32, 3004, 128]
        v_cache_txt = v_cache[:, :, :-recent_size, :].masked_select(~img_mask_k).view(B, H, -1, D) # [1, 32, 92, 128]        

        txt_indices = txt_indices.view(1, 1, -1, 1).expand(k_cache_txt.shape[0], k_cache_txt.shape[1], -1, D)
        img_indices = img_indices.view(1, 1, -1, 1).expand(k_cache_img.shape[0], k_cache_img.shape[1], -1, D)
        # _, recent_topk = torch.topk(attn_weights_sum, -self.recent_size, dim=-1) 
        # recent_topk = recent_topk.sort().values
        # recent_topk_mask = torch.full(attn_weights_sum.shape, 0)
        # top_k=512
        # _, top_k_indices = torch.topk(attn_weights_sum[:, :, -recent_size:], top_k, dim=-1)
        # top_k_indices = top_k_indices.sort().values
        # attn_weights_sum.scatter_(-1, top_k_indices, 0)
        # mask = attn_weights_sum == 0
        # expanded_mask = mask.unsqueeze(-1).expand_as(k_cache)
        # k_cache_topk = torch.masked_select(k_cache, expanded_mask).view(B, H, -1, D)
        # v_cache_topk = torch.masked_select(v_cache, expanded_mask).view(B, H, -1, D)
        # # print(top_k_indices.shape, mask.shape, k_hh_recent.shape) # [B, H, top_k]


        # top_k_indices.view()
        # k_cache_topk = 
        # exit(0)


        k_cache_txt_compressed = k_cache_txt.gather(dim = 2, index = txt_indices) # k_cache = [B, H, L, D]
        k_cache_img_compressed = k_cache_img.gather(dim = 2, index = img_indices) # k_cache = [B, H, L, D]
        k_cache = torch.cat((k_cache_img_compressed, k_cache_txt_compressed, k_cache[:, :, -recent_size:, :]), dim=2)
        # k_cache = torch.cat((k_cache_img_compressed, k_cache_txt_compressed, k_cache[:, :, -recent_size:, :]), dim=2)
        # k_cache = torch.cat((k_cache_img_compressed, k_cache_txt_compressed, k_cache_topk), dim=2)


        v_cache_txt_compressed = v_cache_txt.gather(dim = 2, index = txt_indices) # k_cache = [B, H, L, D]
        v_cache_img_compressed = v_cache_img.gather(dim = 2, index = img_indices) # k_cache = [B, H, L, D]
        v_cache = torch.cat((v_cache_img_compressed, v_cache_txt_compressed, v_cache[:, :, -recent_size:, :]), dim=2)
        # v_cache = torch.cat((v_cache_img_compressed, v_cache_txt_compressed, v_cache_topk), dim=2)

        print(k_cache_txt_compressed.shape, k_cache_img_compressed.shape)
        print(k_cache.shape, v_cache.shape)
        exit(0)
        return (k_cache, v_cache)

# 示例输入
past_key_values = [torch.rand(1, 32, 3096, 128), torch.rand(1, 32, 3096, 128)]
attn_weights = torch.rand(1, 32, 3096, 3096)  # [bsz, num_head, total_seq_len, total_seq_len]

# 初始化并调用
processor = TokenProcessor(image_position=torch.tensor([82, 85, 88, 91, 94, 97]))
result = processor(past_key_values, attn_weights)

# 打印结果
print("Total Tokens:", result["total_tokens"])
print("Image Tokens Shape:", result["image_tokens"].shape)
print("Text Tokens Shape:", result["text_tokens"].shape)
