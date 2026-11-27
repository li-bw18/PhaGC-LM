import torch.nn as nn
import torch.nn.functional as F
import torch
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=50):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
  
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class phage_glm(nn.Module):
    def __init__(self, voc_size=13370, d_model=1280, nhead=20, num_layers=12):
        super().__init__()
        self.embedding = nn.Embedding(voc_size, d_model, padding_idx=0)
        self.direction = nn.Embedding(2, d_model, padding_idx=0)
        self.position_encoding = PositionalEncoding(d_model, max_len=512)
        self.transformer_blocks = nn.ModuleList(
            [nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model, layer_norm_eps=1e-12, activation='gelu', norm_first=True, batch_first=True), 1) for _ in range(num_layers)])
        for name, parameter in self.named_parameters():
            if 'weight' in name and 'norm' not in name:
                nn.init.trunc_normal_(parameter, mean=0, std=0.02, a=-0.04, b=0.04)
            elif 'norm1.weight' in name or 'norm2.weight' in name:
                nn.init.ones_(parameter)
            elif 'bias' in name:
                nn.init.zeros_(parameter)
    
    def forward(self, embeddings, tokens, dirs):
        embeddings = self.embedding(tokens) + self.direction(dirs) + embeddings
        mask = (tokens == 0)
        embeddings = self.position_encoding(embeddings)
        for transformer_block in self.transformer_blocks:
            embeddings = transformer_block(embeddings, src_key_padding_mask=mask)
        return embeddings

class phage_glm_head(nn.Module):
    def __init__(self, voc_size=13370, d_model=1280, nhead=20, num_layers=12):
        super().__init__()
        self.glm = phage_glm(voc_size, d_model, nhead, num_layers)
        self.bias = nn.Parameter(torch.zeros(voc_size))

    def forward(self, embeddings, tokens, dirs):
        x = self.glm(embeddings, tokens, dirs)
        x = F.linear(x, self.glm.embedding.weight) + self.bias
        return x
    
    def get_embedding(self, embeddings, tokens, dirs):
        return self.glm(embeddings, tokens, dirs)
