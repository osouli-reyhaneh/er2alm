import torch
import torch.nn as nn

class DenoiseFilter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
    def forward(self, base_repr, aug_repr):
        g = self.gate(torch.cat([base_repr, aug_repr], dim=-1))
        return g * aug_repr + (1.0 - g) * base_repr

class ER2ALMModel(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, embed_dim)
        self.item_emb = nn.Embedding(num_items + 1, embed_dim)
        self.rag_expansion = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Tanh(), nn.Linear(embed_dim, embed_dim))
        self.denoise = DenoiseFilter(embed_dim)
        self.predictor = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(embed_dim, 1))
    def forward(self, u, i):
        u_feat = self.user_emb(u)
        i_base = self.item_emb(i)
        i_aug = self.rag_expansion(i_base)
        i_denoised = self.denoise(i_base, i_aug)
        return self.predictor(torch.cat([u_feat, i_denoised], dim=-1)).squeeze(-1)
