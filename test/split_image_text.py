import torch

class TokenProcessor:
    def __init__(self, hh_ratio=0.3, recent_ratio=0.1, k_seq_dim=2, image_position=None):
        self.hh_ratio = hh_ratio
        self.recent_ratio = recent_ratio
        self.k_seq_dim = k_seq_dim
        self.image_position = image_position if image_position is not None else torch.tensor([0])
        self.hh_score = None
        self.cache_size = None
        self.hh_size = None
        self.recent_size = None
        self.image_save_ratio = None

    def _update_hh_score(self, attn_score_cache):
        # 根据 attn_score_cache.sum(0).sum(1) 计算 hh_score
        self.hh_score = attn_score_cache.sum(0).sum(1)  # shape [total_seq_len, total_seq_len]

    def __call__(self, past_key_values, attn_score_cache):

        k_cache, v_cache = attn_score_cache[0], attn_score_cache[1]

        if self.hh_ratio is not None and attn_score_cache.shape[-2] > 1:
            self.hh_size = int(attn_score_cache.shape[-1] * self.hh_ratio) # self.hh_size make total_seq_len -> pruned_seq_len
            self.recent_size = int(attn_score_cache.shape[-1] * self.recent_ratio) # self.recent_size make total_seq_len -> recent_seq_len
            self.cache_size = self.hh_size + self.recent_size # 
            self.image_save_ratio = self.hh_ratio
            # print("self.recent_size {}, self.cache_size {}".format(self.recent_size, self.cache_size))
            # self.recent_size 309, self.cache_size 1237

        # 更新 hh_score
        self._update_hh_score(attn_score_cache)

        if past_key_values is None:
            return None

        seq_len = k_cache.size(self.k_seq_dim)

        if seq_len <= self.cache_size:
            return past_key_values

        # hh-selection
        bsz, num_heads, _, head_dim = k_cache.shape  # [bsz, num_heads, seq_len, head_dim]

        hh_score = attn_score_cache.sum(0).sum(1)
        # print(hh_score.shape)
        # exit(0)

        # only-image selection
        image_position = self.image_position.clone()

        for i in range(self.image_position.shape[0]):
            image_position[i] = image_position[i] + 575 * i

        image_mask = torch.full((self.hh_score.shape[0], self.hh_score.shape[1]), 0)

        for i in range(self.image_position.shape[0]):
            image_mask[:, image_position[i]:image_position[i] + 576] = 1

        image_mask = image_mask.to(device=self.hh_score.device, dtype=torch.bool)

        image_hh_score = self.hh_score.masked_select(image_mask).view(self.hh_score.shape[0], -1)

        text_hh_score = self.hh_score.masked_select(~image_mask).view(self.hh_score.shape[0], -1)
        
        # 对图像 tokens 应用 topk
        _, topk_image_indices = torch.topk(self.hh_score[:, :-self.recent_size], self.hh_size, dim=-1)
        topk_image_indices = topk_image_indices.sort().values
        image_tokens = image_tokens.gather(1, topk_image_indices.unsqueeze(-1).expand(-1, -1, image_tokens.shape[-1]))

        # 对文本 tokens 应用 topk
        _, topk_text_indices = torch.topk(self.hh_score[:, :-self.recent_size], self.hh_size, dim=-1)
        topk_text_indices = topk_text_indices.sort().values
        text_tokens = text_tokens.gather(1, topk_text_indices.unsqueeze(-1).expand(-1, -1, text_tokens.shape[-1]))

        print(image_tokens.shape)
        exit(0)

        # _, image_topk = torch.topk(image_hh_score, self.hh_size, dim=-1)
        # image_topk = image_topk.sort().values
        # image_hh_score.scatter_(1, image_topk, 0)
        # mask = (image_hh_score == 0)

        # expanded_mask = mask.unsqueeze(-1).expand_as(k_cache) #The mask is expanded to match the shape of k_cache. The .unsqueeze(-1) adds a dimension at the last position, and .expand_as duplicates the mask to match the dimensions of k_cache.
        
        # k_hh_image = torch.masked_select(k_cache.squeeze(), expanded_mask).view(bsz, num_heads, -1, head_dim)
        # k_hh_text = torch.masked_select(k_cache.squeeze(), ~expanded_mask).view(bsz, num_heads, -1, head_dim)

        print(k_hh_image.shape, k_hh_text.shape)




        # 打印形状以检查结果
        print("image_hh_score.shape: ", image_hh_score.shape)
        print("text_hh_score.shape: ", text_hh_score.shape)

        exit(0)

        _, keep_topk = torch.topk(self.hh_score[:, :-self.recent_size], self.hh_size, dim=-1)
        keep_topk = keep_topk.sort().values

        self.hh_score.scatter_(1, keep_topk, 0)
        self.hh_score[:, -self.recent_size:] = 0
        mask = self.hh_score >= 0
        expanded_mask = mask.unsqueeze(-1).expand_as(k_cache)

        # 选出 image tokens 和 text tokens
        image_token_mask = (image_mask < 0) & mask  # Image tokens mask
        text_token_mask = (image_mask >= 0) & mask  # Text tokens mask

        image_tokens = torch.masked_select(k_cache.squeeze(), image_token_mask.unsqueeze(-1)).view(bsz, num_heads, -1, head_dim)
        text_tokens = torch.masked_select(k_cache.squeeze(), text_token_mask.unsqueeze(-1)).view(bsz, num_heads, -1, head_dim)

        # 返回结果：总的token，image tokens，text tokens
        total_tokens = seq_len

        return {
            "total_tokens": total_tokens,
            "image_tokens": image_tokens,  # Shape [bsz, num_head, image_seq_len, head_dim]
            "text_tokens": text_tokens    # Shape [bsz, num_head, text_seq_len, head_dim]
        }

# 示例输入
past_key_values = [torch.rand(1, 32, 3096, 128), torch.rand(1, 32, 3096, 128)]
attn_score_cache = torch.rand(1, 32, 3096, 3096)  # [bsz, num_head, total_seq_len, total_seq_len]

# 初始化并调用
processor = TokenProcessor(image_position=torch.tensor([82, 85, 88, 91, 94, 97]))
result = processor(past_key_values, attn_score_cache)

# 打印结果
print("Total Tokens:", result["total_tokens"])
print("Image Tokens Shape:", result["image_tokens"].shape)
print("Text Tokens Shape:", result["text_tokens"].shape)
