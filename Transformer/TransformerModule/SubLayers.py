import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .Attention import ScaledDotProductAttention, SparseScaledDotProductAttention
from .PositionalEncoding import ALiBiPositionalEncoding

class MultiHeadAttention(nn.Module):
    ''' Multi-Head Attention module '''

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.alibi_encoding = ALiBiPositionalEncoding(n_head)
    
    def forward(self, q, k, v, mask, alibi=False):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv -> batch size * sequence length * number of head * head size
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.

        if alibi:
            q, attn = self.attention(q, k, v, mask=mask, alibi_encoding=self.alibi_encoding)
        else:
            q, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        q += residual

        q = self.layer_norm(q)

        return q, attn
    
class MultiLayerPerceptron(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x
    
    
class SparseMultiHeadAttention(nn.Module):
    ''' Multi-Head Attention module '''

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        self.sparse_attention = SparseScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.alibi_encoding = ALiBiPositionalEncoding(n_head)
    
    def forward(self, q, k, v, window_size, mask, alibi=False, global_positions=None):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv -> batch size * sequence length * number of head * head size
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.

        if alibi:
            q, attn = self.sparse_attention(q, k, v, window_size, mask=mask, alibi_encoding=self.alibi_encoding, global_positions=global_positions)
        else:
            q, attn = self.sparse_attention(q, k, v, window_size, mask=mask, global_positions=global_positions)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        q += residual

        q = self.layer_norm(q)

        return q, attn
    

class DisentangledAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, max_relative_position, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        # Linear layers for content-based attention
        self.w_q_content = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_k_content = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_v_content = nn.Linear(d_model, n_head * d_v, bias=False)

        # Linear layers for relative position-based attention
        self.w_q_pos = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_k_pos = nn.Linear(d_model, n_head * d_k, bias=False)

        # Final linear layer
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        # Position embeddings (relative)
        self.relative_position_embeddings = nn.Embedding(2 * max_relative_position + 1, d_k)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, q, k, v, mask=None):
        sz_b, len_q, _ = q.size()
        sz_b, len_k, _ = k.size()
        sz_b, len_v, _ = v.size()

        residual = q

        # Compute content-based projections
        q_content = self.w_q_content(q).view(sz_b, len_q, self.n_head, self.d_k)
        k_content = self.w_k_content(k).view(sz_b, len_k, self.n_head, self.d_k)
        v_content = self.w_v_content(v).view(sz_b, len_v, self.n_head, self.d_v)

        # Compute relative position-based projections
        q_pos = self.w_q_pos(q).view(sz_b, len_q, self.n_head, self.d_k)
        k_pos = self.w_k_pos(k).view(sz_b, len_k, self.n_head, self.d_k)

        q_content, k_content, v_content, q_pos = q_content.transpose(1, 2), k_content.transpose(1, 2), v_content.transpose(1, 2), q_pos.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)  

        attn_content_to_content, _ = self.attention(q_content, k_content, v_content, mask=mask) #

        relative_positions = self.compute_relative_positions(len_q, len_k, k_content.device)
        relative_position_embeddings = self.relative_position_embeddings(relative_positions)    
        relative_position_embeddings = relative_position_embeddings.view(
            sz_b, len_q, self.n_head, self.d_k
        )
        relative_position_embeddings = relative_position_embeddings.transpose(1, 2)
        attn_content_to_position, _ = self.attention(q_content, relative_position_embeddings, v_content, mask=mask) #
        attn_position_to_content, _ = self.attention(k_content, q_pos, v_content, mask=mask)    #

        attn = attn_content_to_content + attn_content_to_position + attn_position_to_content
        attn = attn.view(sz_b, len_q, -1)
        attn = self.dropout(self.fc(attn))
        attn = self.layer_norm(attn + residual)

        return attn, None

    def compute_relative_positions(self, len_q, len_k, device):
        range_vec_q = torch.arange(len_q, device=device)
        range_vec_k = torch.arange(len_k, device=device)
        distance_mat = range_vec_k[None, :] - range_vec_q[:, None]
        max_relative_position = (self.relative_position_embeddings.num_embeddings - 1) // 2
        distance_mat_clipped = torch.clamp(distance_mat, -max_relative_position, max_relative_position)
        final_mat = distance_mat_clipped + max_relative_position
        return final_mat