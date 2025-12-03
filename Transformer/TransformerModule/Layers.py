''' Define the Layers '''
import torch.nn as nn
import torch
from .SubLayers import MultiHeadAttention, MultiLayerPerceptron, SparseMultiHeadAttention, DisentangledAttention

class EncoderLayer(nn.Module):
    ''' Compose with two layers '''

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.MLP = MultiLayerPerceptron(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, slf_attn_mask, alibi=False):
        enc_output, enc_slf_attn = self.self_attention(enc_input, enc_input, enc_input, mask=slf_attn_mask, alibi=alibi)
        enc_output = self.MLP(enc_output)
        return enc_output, enc_slf_attn
    
    
class SparseEncoderLayer(nn.Module):
    ''' Compose with two layers '''

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super(SparseEncoderLayer, self).__init__()
        self.self_attention = SparseMultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.MLP = MultiLayerPerceptron(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, window_size, slf_attn_mask, alibi=False, global_positions=None):
        enc_output, enc_slf_attn = self.self_attention(enc_input, enc_input, enc_input, window_size, mask=slf_attn_mask, alibi=alibi, global_positions=global_positions)
        enc_output = self.MLP(enc_output)
        return enc_output, enc_slf_attn
    
class DisentangledEncoderLayer(nn.Module):
    ''' Compose with two layers '''

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, max_relative_position, dropout=0.1):
        super(DisentangledEncoderLayer, self).__init__()
        self.self_attention = DisentangledAttention(n_head, d_model, d_k, d_v, max_relative_position, dropout=dropout)
        self.MLP = MultiLayerPerceptron(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, slf_attn_mask):
        enc_output, enc_slf_attn = self.self_attention(enc_input, enc_input, enc_input, mask=slf_attn_mask)
        enc_output = self.MLP(enc_output)
        return enc_output, enc_slf_attn


# Not Used
class DecoderLayer(nn.Module):
    ''' Compose with three layers '''

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        # self.encoder_decoder_attention = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.MLP = MultiLayerPerceptron(d_model, d_inner, dropout=dropout)

    def forward(self, dec_input, enc_output, slf_attn_mask=None, dec_enc_attn_mask=None, alibi=None):
        dec_output, dec_slf_attn = self.self_attention(dec_input, dec_input, dec_input, mask=slf_attn_mask, alibi=alibi)
        # dec_output, dec_enc_attn = self.encoder_decoder_attention(dec_output, enc_output, enc_output, mask=dec_enc_attn_mask)
        dec_output = self.MLP(dec_output)
        return dec_output, dec_slf_attn
    
