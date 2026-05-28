import torch

def compress_matrix(X, pruned_dim): # [num_heads, kv_seq_len] -> [num_heads, pruned_kv_seq_len]
    # Perform SVD on the original matrix X
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    # print("U.shape, S.shape, Vt.shape", U.shape, S.shape, Vt.shape) # torch.Size([5, 3]) torch.Size([3]) torch.Size([3, 3])
    # Select the top 'pruned_dim' singular values and corresponding vectors
    U_compressed = U[:, :pruned_dim]  # Top pruned_dim columns of U 
    S_compressed = S[:pruned_dim]     # Top pruned_dim singular values
    Vt_compressed = Vt[:pruned_dim, :]  # Top pruned_dim rows of Vt 
    # print("U_compressed.shape, S_compressed.shape, Vt_compressed.shape", U_compressed.shape, S_compressed.shape, Vt_compressed.shape) # torch.Size([5, 2]) torch.Size([2]) torch.Size([2, 3])

    # # Reconstruct the compressed matrix X_compressed
    # X_recovered = torch.matmul(U_compressed, torch.diag(S_compressed)) @ Vt_compressed
    # print("X_recovered.shape: ", X_recovered.shape)

    # print(X, X_recovered) # not same but softmax (which value bigger) and column和rows的相关性 all are the same.

    # X_compressed = torch.diag(S_compressed) @ Vt_compressed # 剪裁的是dim=-1
    # X_compressed = U_compressed  @ torch.diag(S_compressed) # 剪裁的是dim=0

    column_contributions = torch.norm(Vt_compressed, dim=0)  # L2 norm of rows in Vt_compressed
    # Get the indices of the most contributing vectors (sorted in descending order)
    _, top_indices = torch.sort(column_contributions, descending=True)
    # print(X_compressed.shape)
    print("top_indices.shape", top_indices.shape)
    # exit(0)
    return U_compressed, S_compressed, Vt_compressed, top_indices


def kv_cache(past_key_values, attn_score_cache, pruned_kv_seq_len=7, recent_size=5): #past_key_values[0]: [batch_size, num_heads, kv_seq_len, head_dim]; attn_score_cache: [batch_size, num_heads, q_seq_len, kv_seq_len]
# #     # 在attn里这一句调用kv_cache: “
# #     #         past_key_value = self.kv_cache(past_key_value, attn_weights.detach().clone()) 
# #     # Check the initial shape of attention score cache
# #     # print("attn_score_cache.shape: ", attn_score_cache.shape)  # torch.Size([1, 32, 3098, 3098]) Shape: [batch_size, num_heads, q_seq_len, kv_seq_len]
# 
# #     # attn_score_cache = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    

    k_cache = past_key_values[0]
    v_cache = past_key_values[1]

    batch_size, num_heads, kv_seq_len, head_dim = k_cache.shape

    hh_score = attn_score_cache.sum(0).sum(1)
    hh_size = attn_score_cache.shape[-1]
    # print(hh_score.shape, hh_size)
    _ , keep_topk = torch.topk(hh_score[:, :recent_size], hh_size, dim=-1) 
    
    keep_topk = keep_topk.sort().values

    # mask those keeping tokens
    hh_score.scatter_(1, keep_topk, 0)
    hh_score[:, -recent_size:] = 0
    mask = hh_score >= 0



    expanded_mask = mask.unsqueeze(-1).expand_as(past_key_values[0]) #The mask is expanded to match the shape of past_key_values[0]. The .unsqueeze(-1) adds a dimension at the last position, and .expand_as duplicates the mask to match the dimensions of past_key_values[0].



    k_hh_recent = torch.masked_select(past_key_values[0].squeeze(), expanded_mask).view(bsz, num_heads, -1, head_dim)
    v_hh_recent = torch.masked_select(past_key_values[1].squeeze(), expanded_mask).view(bsz, num_heads, -1, head_dim)

    k_hh_pruned = torch.masked_select(past_key_values[0], ~expanded_mask).view(bsz, num_heads, -1, head_dim)



    U_compressed, S_compressed, Vt_compressed, top_indices = compress_matrix(k_hh_pruned, pruned_dim=pruned_kv_seq_len) # hh_score_pruned: [num_heads, pruned_kv_seq_len]

    # k_score = k_cache.view(-1, kv_seq_len) # [num_heads, kv_seq_len] find a [kv_seq_len, pruned_kv_seq_len]
    # v_score = v_cache.view(-1, kv_seq_len)
    
    # X_compressed = torch.diag(S_compressed) @ Vt_compressed # X_compressed: [pruned_kv_seq_len, kv_seq_len]
    
    # k_score = k_score @ X_compressed.T # [-1, pruned_kv_seq_len]
    # v_score = v_score @ X_compressed.T # [-1, pruned_kv_seq_len]

    # k_cache = k_score.view(batch_size, num_heads, -1, head_dim)
    # v_cache = v_cache.view(batch_size, num_heads, -1, head_dim)

    # # print(k_cache.shape)
    
    # k_cache = k_cache.view(batch_size, num_heads, pruned_kv_seq_len, head_dim)
    # v_cache = v_cache.view(batch_size, num_heads, pruned_kv_seq_len, head_dim)

# #     # k_cache_pruned = k_cache.T @ hh_score_pruned # [num_heads, pruned_kv_seq_len].T @ [num_heads, kv_seq_len]
# #     # v_cache_pruned = v_cache.T
# #     # k_hh_pruned = past_key_values[0] *  # [batch_size, kv_seq_len] @ [kv_seq_len, pruned_kv_seq_len] -> [batch_size, pruned_kv_seq_len]
        # print("k_cache, v_cache", k_cache.shape, v_cache.shape)
    return (k_cache, v_cache) # 实际上就是 past_key_values[0], past_key_values[1] [batch_size, num_heads, pruned_kv_seq_len, head_dim]


if __name__ == "__main__":

    bsz, num_heads, q_seq_len, kv_seq_len = 1, 32, 3098, 3098

    pruned_kv_seq_len = 5

    head_dim = 128 #
    
    attn_score_cache = torch.randn(bsz, num_heads, q_seq_len, kv_seq_len)

    k_cache = torch.randn(bsz, num_heads, kv_seq_len, head_dim)
    v_cache = torch.randn(bsz, num_heads, kv_seq_len, head_dim)
    past_key_values = (k_cache, v_cache)

    past_key_values = kv_cache(past_key_values, attn_score_cache, pruned_kv_seq_len=5)

    print(past_key_values[0].shape, past_key_values[1].shape)

    # X = torch.randn(kv_seq_len, head_dim) # 

    # # Compress the matrix
    # X_compressed, S_compressed, U, S, Vt = compress_matrix(X, pruned_kv_seq_len)
    
    # # print("\nSummary of Shapes:")
    # # print(f"Original Matrix Shape (X): {X.shape}")
    # # print(f"Compressed Matrix Shape (X_compressed): {X_compressed.shape}")
    # # print(f"Original Singular Values Shape (S): {S}")
    # # print(f"Compressed Singular Values Shape (S_compressed): {S_compressed}")


    # # _, S, _ = torch.linalg.svd(X_compressed, full_matrices=False)
    # # print(S) # correct !