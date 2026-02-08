# -*- coding: utf-8 -*-
"""
Architecture GPT pour la génération de descriptions d'escrime

Ce module implémente un modèle de type GPT simplifié composé de :
- Couches d'attention multi-têtes avec masque causal
- Blocs feed-forward
- Normalisation par couche
- Embeddings de tokens et de positions

Auteur : Othmane Elfarouqy
Université de Lille - M2 Data Science/IA
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import re


class FeedForward(nn.Module):
    """Réseau feed-forward avec activation ReLU"""
    
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.ReLU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    """Attention multi-têtes avec masquage causal pour génération autoregressive"""
    
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out doit être divisible par num_heads"
        
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        
        # Projections linéaires pour Q, K, V
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        
        # Masque causal (triangulaire supérieur)
        self.register_buffer(
            "mask", 
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        
        # Calcul de Q, K, V
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        
        # Reshape pour attention multi-têtes
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        
        # Transposition pour calcul d'attention
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        
        # Calcul des scores d'attention
        attn_scores = queries @ keys.transpose(2, 3)
        
        # Application du masque causal
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        
        # Softmax et dropout
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Application de l'attention aux valeurs
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        
        return context_vec


class LayerNorm(nn.Module):
    """Normalisation par couche"""
    
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class TransformerBlock(nn.Module):
    """Bloc transformer complet avec attention et feed-forward"""
    
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Bloc attention avec connexion résiduelle
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        
        # Bloc feed-forward avec connexion résiduelle
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        
        return x


class GPTModel(nn.Module):
    """Modèle GPT complet pour génération de texte"""
    
    def __init__(self, cfg):
        super().__init__()
        
        # Embeddings de tokens et de positions
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        
        # Empilement de blocs transformer
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        
        # Couches de sortie
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        
        # Embeddings de tokens
        tok_embeds = self.tok_emb(in_idx)
        
        # Embeddings de positions
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        
        # Combinaison des embeddings et dropout
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        
        # Passage dans les blocs transformer
        x = self.trf_blocks(x)
        
        # Normalisation finale et projection vers le vocabulaire
        x = self.final_norm(x)
        logits = self.out_head(x)
        
        return logits


class GPTDatasetV1(Dataset):
    """Dataset pour entraînement GPT avec fenêtre glissante"""
    
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        
        # Tokenisation du texte complet
        token_ids = tokenizer.encode(txt)
        
        # Création des fenêtres glissantes
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

    def __len__(self):
        return len(self.input_ids)


class SimpleTokenizerV2:
    """Tokenizer simple au niveau des mots avec tokens spéciaux"""
    
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        """Encode le texte en identifiants de tokens"""
        # Découpage sur la ponctuation et les espaces
        preprocessed = re.split(r'([,.:;?_!"()`]|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        
        # Remplacement des tokens inconnus
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>" 
            for item in preprocessed
        ]
        
        # Conversion en identifiants
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        """Décode les identifiants de tokens en texte"""
        # Conversion des identifiants en tokens
        text = " ".join([self.int_to_str.get(i, "<|unk|>") for i in ids])
        
        # Suppression des espaces avant la ponctuation
        text = re.sub(r'\s+([,.:;?!"()`])', r'\1', text)
        
        return text
