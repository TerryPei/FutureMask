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
        bsz, num_heads, _, head_dim = k_cache.shape
        B, H, Lq, Lk = attn_weights.shape

        if self.hh_ratio is not None and attn_weights.shape[-2] > 1:
            self.hh_size = int(attn_weights.shape[-1] * self.hh_ratio) # self.hh_size make total_seq_len -> pruned_seq_len
            self.recent_size = int(attn_weights.shape[-1] * self.recent_ratio) # self.recent_size make total_seq_len -> recent_seq_len
            self.cache_size = self.hh_size + self.recent_size # 
            self.image_save_ratio = self.hh_ratio
            # print("self.recent_size {}, self.cache_size {}".format(self.recent_size, self.cache_size))
            # self.recent_size 309, self.cache_size 1237

        # 更新 hh_score
        self._update_hh_score(attn_weights)

        # ######################################## Image 有 96192 远多于 txt 2880 ######################################## 
        # image_position = self.image_position.clone()
        # for i in range(self.image_position.shape[0]):
        #     image_position[i] = image_position[i] + 575 * i
        # anti_image_mask = torch.full((self.hh_score.shape[0], self.hh_score.shape[1]), 0)
        # for i in range(self.image_position.shape[0]):
        #     anti_image_mask[:, image_position[i]:image_position[i]+576] = -65516
        # anti_image_mask = anti_image_mask.to(device=self.hh_score.device, dtype=self.hh_score.dtype)
        # anti_image_mask[:, -self.recent_size:] = -65516
        # #         # 统计 anti_image_mask 中等于 0 的数量
        # #         # 统计每一列中-65516和0的数量
        # # image_token_counts = (anti_image_mask == -65516).any(dim=0).sum().item()
        # # non_image_token_counts = (anti_image_mask == 0).any(dim=0).sum().item()

        # # # 打印结果
        # # print("图像 token 的数量：", image_token_counts) 3006
        # # print("非图像 token 的数量：", non_image_token_counts) 90
        # self.hh_score = self.hh_score + anti_image_mask
        # # # Checking shapes after the image mask
        # # print("anti_image_mask.shape: ", anti_image_mask.shape)  # [32, 3098] Shape: [num_heads, seq_len] [num_heads, self.cache_size]
        # _, keep_topk = torch.topk(self.hh_score[:, :-self.recent_size], self.hh_size, dim=-1) # torch.topk returns the top self.hh_size values along the last dimension (dim=-1), ignoring the last self.recent_size elements. It returns both values and indices, but only the indices (keep_topk) are kept.
        # # Shape of keep_topk: [32, self.hh_size] (since torch.topk is applied to [32, 3098 - recent_size], and we take the top self.hh_size elements).
        # keep_topk = keep_topk.sort().values
        # # print(keep_topk.shape) # [32, 309]
        # # mask those keeping tokens
        # self.hh_score.scatter_(-1, keep_topk, 0)
        # self.hh_score[:, -self.recent_size:] = 0 # 309
        # mask = self.hh_score >= 0 # [32, 3098]
        # print(torch.sum(mask, axis=1)) # 618
        # # print(self.hh_score[:, -self.recent_size:].shape, self.recent_size) # torch.Size([32, 309]) 309

        # expanded_mask = mask.unsqueeze(-1).expand_as(past_key_values[0]) #The mask is expanded to match the shape of past_key_values[0]. The .unsqueeze(-1) adds a dimension at the last position, and .expand_as duplicates the mask to match the dimensions of past_key_values[0].
        # k_hh_recent = torch.masked_select(past_key_values[0].squeeze(), expanded_mask).view(bsz, num_heads, -1, head_dim)
        # v_hh_recent = torch.masked_select(past_key_values[1].squeeze(), expanded_mask).view(bsz, num_heads, -1, head_dim)
        # print(v_hh_recent.shape, v_hh_recent.shape)
        
        # exit(0)
        # ######################################## Image 有 96192 远多于 txt 2880 ######################################## 
        
        if past_key_values is None:
            return None

        seq_len = k_cache.size(self.k_seq_dim)

        if seq_len <= self.cache_size:
            return past_key_values

        _, _, _, D = k_cache.shape  # [bsz, num_heads, seq_len, head_dim]

        # hh_score = attn_weights.sum(0).sum(1)
        # only-image selection
        image_position = self.image_position.clone()

        for i in range(self.image_position.shape[0]):
            image_position[i] = image_position[i] + 575 * i

        img_mask = torch.full((Lk,), 0)

        for i in range(self.image_position.shape[0]):
            img_mask[image_position[i]:image_position[i] + 576] = 1
        
        # img_mask[-self.recent_size:] = -65516
        # # print(img_mask.sum())
        # # img_mask.view(1, 1, 1, -1).expand(B, H, Lq, -1)
        
        # attn_sum = attn_weights.sum(dim=-2) # [B, H, Lk]
        # attn_sum = attn_sum + img_mask.view(1, 1, -1).expand(B, H, Lk)
        # _, keep_topk = torch.topk(attn_sum[:, :, :-self.recent_size], self.hh_size, dim=-1)
        # # print(keep_topk.shape) # [1, 32, 309] correct!
        # keep_topk = keep_topk.sort().values
        
        # attn_sum.scatter_(-1, keep_topk, 0)
        # attn_sum[:, :, :-self.recent_size] = 0
        # mask = attn_sum >= 0 # [B, H, Lk] [1, 32, 3096]
        # print(torch.sum(mask, axis=-1))
        # # print(mask.shape)
        # expanded_mask = mask.unsqueeze(-1).expand_as(k_cache) 
        # k_hh_recent = torch.masked_select(k_cache, expanded_mask).view(bsz, num_heads, -1, head_dim)
        # v_hh_recent = torch.masked_select(v_cache, expanded_mask).view(bsz, num_heads, -1, head_dim)

        # print(self.recent_size, self.hh_size) # 309
        # print(v_hh_recent.shape, v_hh_recent.shape)
        
        # exit(0)
        # # print(img_mask.sum()) # 3006

        img_mask = img_mask.to(device=attn_weights.device, dtype=torch.bool)

        img_mask_k = img_mask.view(1, 1, -1, 1).expand(B, H, -1, D)
        k_cache_img = k_cache.masked_select(img_mask_k).view(B, H, -1, D) # [1, 32, 3004, 128]
        k_cache_txt = k_cache.masked_select(~img_mask_k).view(B, H, -1, D) # [1, 32, 92, 128]
        
        img_mask_attn = img_mask.view(1, 1, 1, -1).expand(B, H, Lq, -1)  # 扩展到与 attn 匹配的形状
        img_attn_weights = attn_weights.masked_select(img_mask_attn).view(B, H, Lq, -1)
        txt_attn_weights = attn_weights.masked_select(~img_mask_attn).view(B, H, Lq, -1)
        
        print(img_attn_weights.shape, txt_attn_weights.shape, txt_attn_weights.sum(dim=-2).shape) # torch.Size([1, 32, 3096, 3004]) torch.Size([1, 32, 3096, 92])
        # exit(0)

        img_attn_weights_sum = img_attn_weights.sum(dim=-2).squeeze(0) # [1, 32, 3004]
        txt_attn_weights_sum = txt_attn_weights.sum(dim=-2).squeeze(0) # [1, 32, 92]

        img_norm = F.normalize(img_attn_weights_sum, p=2, dim=0)  # shape [32, 3004]
        txt_norm = F.normalize(txt_attn_weights_sum, p=2, dim=0)  # shape [32, 92]

        sim = torch.matmul(img_norm.T, txt_norm)  # [3004, 92]

        top_k_img = 32
        top_k_txt = topk = self.cache_size - self.recent_size - top_k_img
        txt_top_scores, txt_indices = torch.topk(torch.sum(sim, dim=0), 10)
        img_top_scores, img_indices = torch.topk(torch.sum(sim, dim=1), 10)

        txt_indices = txt_indices.view(1, 1, -1, 1).expand(k_cache_txt.shape[0], k_cache_txt.shape[1], -1, D)
        img_indices = img_indices.view(1, 1, -1, 1).expand(k_cache_img.shape[0], k_cache_img.shape[1], -1, D)

        k_cache_txt_compressed = k_cache_txt.gather(dim = 2, index = txt_indices) # k_cache = [B, H, L, D]
        k_cache_img_compressed = k_cache_img.gather(dim = 2, index = img_indices) # k_cache = [B, H, L, D]
        k_compressed = torch.cat((k_cache_img_compressed, k_cache_txt_compressed), dim=2)

        v_cache_txt_compressed = v_cache_txt.gather(dim = 2, index = txt_indices) # k_cache = [B, H, L, D]
        v_cache_img_compressed = v_cache_img.gather(dim = 2, index = img_indices) # k_cache = [B, H, L, D]
        v_compressed = torch.cat((v_cache_img_compressed, v_cache_txt_compressed), dim=2)


        print(k_cache_txt_compressed.shape, k_cache_img_compressed.shape, k_compressed.shape)
        

        # # img_indices_exd = img_indices.expand(-1, -1, -1, head_dim)
        # # print(img_indices_exd.shape)
        
        

        # exit(0)
        # # _, img_indices = torch.topk(sim, k, dim=1)
        # # _, txt_indices = torch.topk(sim, k, dim=0)




        # # cross = img_attn_weights @ txt_attn_weights.T # [B, H, Li, Lt]
        # cross_sum = cross.sum(dim=-2) # [B, H, Lt]
        # indices = cross.topk(topk, dim=-2).indices
        # print(len(indices))


        # topk = self.cache_size - self.recent_size
        # # print(topk, self.cache_size, self.recent_size) # 928 1237 309
        # image_attn_weights_sum = image_attn_weights[:, :, -self.recent_size:, :-self.recent_size].sum(dim = -2)
        # indices = image_attn_weights_sum.topk(topk, dim=-1).indices
        # indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        # k_img_compress = k_cache[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
        # v_img_compress = v_cache[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
        # # print(v_img_compress.shape) # torch.Size([1, 32, 928, 128])

        
        # # text_attn_weights_sum = text_attn_weights.sum(dim = -2)

        # # print(text_attn_weights_sum.shape, topk) #torch.Size([1, 32, 92]) 928
        # indices = text_attn_weights_sum.topk(topk, dim=-1).indices
        # indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        # k_txt_compress = k_cache[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
        # v_txt_compress = v_cache[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
        
        # k_txt_compress = k_txt_compress

        # k_cache = torch.cat([k_img_compress, k_txt_compress], dim = 2)
        # v_cache = torch.cat([v_img_compress, v_txt_compress], dim = 2)
        
        # print(k_cache.shape, v_cache.shape)
        # exit(0)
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
