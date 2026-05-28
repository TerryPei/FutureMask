import torch
import torch.nn as nn
import torch.nn.functional as F

num_embeddings = 5  
embedding_dim = 3   

embedding = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
linear = nn.Linear(in_features=num_embeddings, out_features=embedding_dim, bias=False)

with torch.no_grad():
    linear.weight.copy_(embedding.weight.data.transpose(0, 1))

print("Embedding 层的权重：\n", embedding.weight.data)
print("\nLinear 层的权重（转置后）：\n", linear.weight.data)

input_indices = torch.tensor([0, 2, 4])  
one_hot_input = F.one_hot(input_indices, num_classes=num_embeddings).float()

embedding_output = embedding(input_indices)
linear_output = linear(one_hot_input)

print("\nEmbedding 层的输出：\n", embedding_output)
print("\nLinear 层的输出：\n", linear_output)

print("\n输出是否相同：", torch.allclose(embedding_output, linear_output))
