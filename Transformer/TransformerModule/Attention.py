import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaledDotProductAttention(nn.Module):
    ''' Scaled Dot-Product Attention '''

    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask, alibi_encoding=None):

        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        if alibi_encoding is not None:
            attn = alibi_encoding(attn)

        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(self.dropout(attn), v)

        return output, attn
    
class SparseScaledDotProductAttention(nn.Module):
    ''' Scaled Dot-Product Attention '''

    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, window_size, mask, alibi_encoding=None, global_positions=None):
        seq_len = q.size(2)
        attn_output = torch.zeros_like(q)
        
        for i in range(seq_len):
            start = max(0, i - window_size)
            end = min(seq_len, i  + 1)

            q_slice = q[:, :, i:i+1, :] 
            if global_positions and i in global_positions:
                k_slice = k  
                v_slice = v
            else:
                k_slice = k[:, :, start:end, :]  
                v_slice = v[:, :, start:end, :]  
            attn_scores = torch.matmul(q_slice / self.temperature, k_slice.transpose(2, 3))
            attn_weights = F.softmax(attn_scores, dim=-1)
            
            attn_output[:, :, i:i+1, :] = torch.matmul(attn_weights, v_slice)
        return attn_output, None 