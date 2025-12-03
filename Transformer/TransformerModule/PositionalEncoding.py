import torch
import torch.nn as nn
import numpy as np
import math

class PositionalEncoding(nn.Module):

    def __init__(self, d_hid, n_position=200):
        super(PositionalEncoding, self).__init__()

        # Not a parameter
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(n_position, d_hid))

    def _get_sinusoid_encoding_table(self, n_position, d_hid):
        ''' Sinusoid position encoding table '''

        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x):
        return x + self.pos_table[:, :x.size(1)].clone().detach()
    

    
class ALiBiPositionalEncoding(nn.Module):
    def __init__(self, n_head, max_seq_len=200):
        super(ALiBiPositionalEncoding, self).__init__()
        # Initialize slopes for ALiBi encoding (different for each head)
        self.slopes = self.get_slopes(n_head)
        self.max_seq_len = max_seq_len

    def get_slopes(self, n):
        """Generate slopes for each attention head as per the ALiBi paper."""
        def get_slopes_power_of_2(n):
            start = 2 ** (-2 ** -(math.log2(n) - 3))
            ratio = start
            return [start * (ratio ** i) for i in range(n)]
        
        # If n is a power of 2, directly calculate slopes; otherwise, append for odd numbers
        if math.log2(n).is_integer():
            return get_slopes_power_of_2(n)
        else:
            closest_power_of_2 = 2 ** math.floor(math.log2(n))
            return get_slopes_power_of_2(closest_power_of_2) + get_slopes_power_of_2(2 * closest_power_of_2)[0::2][:n - closest_power_of_2]

    def forward(self, attention_scores):
        """
        Apply ALiBi positional bias to the attention scores.
        attention_scores: tensor of shape (batch_size, n_head, seq_len, seq_len)
        """
        batch_size, n_head, seq_len, *_ = attention_scores.size()
        
        # Create relative position matrix
        relative_positions = torch.arange(seq_len, dtype=torch.long, device=attention_scores.device).view(1, 1, -1) - \
                             torch.arange(seq_len, dtype=torch.long, device=attention_scores.device).view(1, -1, 1)
        
        # Create bias matrix (batch_size, n_head, seq_len, seq_len)
        alibi_bias = torch.zeros((batch_size, n_head, seq_len, seq_len), device=attention_scores.device)
        for i in range(n_head):
            alibi_bias[:, i, :, :] = relative_positions * self.slopes[i]
        
        return attention_scores + alibi_bias