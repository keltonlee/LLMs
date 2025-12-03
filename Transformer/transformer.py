# add all  your Encoder and Decoder code here
import torch
import torch.nn as nn
import numpy as np
from TransformerModule.Layers import EncoderLayer, DecoderLayer, SparseEncoderLayer, DisentangledEncoderLayer
from TransformerModule.PositionalEncoding import PositionalEncoding

def get_pad_mask(seq, pad_idx):
    return (seq != pad_idx).unsqueeze(-2)

def get_subsequent_mask(seq):
    ''' For masking out the subsequent info. '''
    sz_b, len_s = seq.size()
    subsequent_mask = (1 - torch.tril(
        torch.ones((1, len_s, len_s), device=seq.device), diagonal=1)).bool()
    return subsequent_mask

class Encoder(nn.Module):
    ''' A encoder model with self attention mechanism. '''

    def __init__(
            self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, dropout=0.1, n_position=200, scale_emb=False):

        super().__init__()

        self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model

    def forward(self, src_seq, src_mask=None, return_attns=False):

        enc_slf_attn_list = []

        # -- Forward
        enc_output = self.src_word_emb(src_seq)
        if self.scale_emb:
            enc_output *= self.d_model ** 0.5
        enc_output = self.dropout(self.position_enc(enc_output))
        enc_output = self.layer_norm(enc_output)

        for enc_layer in self.layer_stack:
            enc_output, enc_slf_attn = enc_layer(enc_output, slf_attn_mask=src_mask)
            enc_slf_attn_list += [enc_slf_attn] if return_attns else []

        if return_attns:
            return enc_output, enc_slf_attn_list
        return enc_output,

class Decoder(nn.Module):
    def __init__(
            self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, dropout=0.1, n_position=200, scale_emb=False, alibi=False):

        super().__init__()

        self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.alibi_enc = alibi
        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model
        self.Linear = nn.Linear(d_model, n_src_vocab)

    def forward(self, src_seq, src_mask = None, return_attns=False):
        dec_slf_attn_list = []

        # -- Forward
        dec_output = self.src_word_emb(src_seq)
        if self.scale_emb:
            dec_output *= self.d_model ** 0.5
        if self.alibi_enc:
            dec_output = self.dropout(dec_output)
        else:    
            dec_output = self.dropout(self.position_enc(dec_output))
        dec_output = self.layer_norm(dec_output)

        for dec_layer in self.layer_stack:
            dec_output, dec_slf_attn = dec_layer(dec_output, slf_attn_mask=src_mask, alibi=self.alibi_enc)
            dec_slf_attn_list += [dec_slf_attn] if return_attns else []

        dec_output = self.Linear(dec_output)

        if return_attns:
            return dec_output, dec_slf_attn_list
        return dec_output,


class SparseDecoder(nn.Module):
    def __init__(
            self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, dropout=0.1, n_position=200, scale_emb=False, alibi=False):

        super().__init__()

        self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.alibi_enc = alibi
        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            SparseEncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model
        self.Linear = nn.Linear(d_model, n_src_vocab)

    def forward(self, src_seq, window_size, src_mask = None, return_attns=False, global_positions=None):
        dec_slf_attn_list = []

        # -- Forward
        dec_output = self.src_word_emb(src_seq)
        if self.scale_emb:
            dec_output *= self.d_model ** 0.5
        if self.alibi_enc:
            dec_output = self.dropout(dec_output)
        else:    
            dec_output = self.dropout(self.position_enc(dec_output))
        dec_output = self.layer_norm(dec_output)

        for dec_layer in self.layer_stack:
            dec_output, dec_slf_attn = dec_layer(dec_output, window_size, slf_attn_mask=src_mask, alibi=self.alibi_enc, global_positions=global_positions)
            dec_slf_attn_list += [dec_slf_attn] if return_attns else []

        dec_output = self.Linear(dec_output)

        if return_attns:
            return dec_output, dec_slf_attn_list
        return dec_output,


class DisentangledDecoder(nn.Module):
    def __init__(
            self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, max_relative_position, dropout=0.1, n_position=200, scale_emb=False):

        super().__init__()

        self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            DisentangledEncoderLayer(d_model, d_inner, n_head, d_k, d_v, max_relative_position, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model
        self.Linear = nn.Linear(d_model, n_src_vocab)

    def forward(self, src_seq, src_mask = None, return_attns=False):

        dec_slf_attn_list = []

        # -- Forward
        dec_output = self.src_word_emb(src_seq)
        if self.scale_emb:
            dec_output *= self.d_model ** 0.5
        
        dec_output = self.dropout(dec_output)
        dec_output = self.layer_norm(dec_output)

        for dec_layer in self.layer_stack:
            dec_output, dec_slf_attn = dec_layer(dec_output, slf_attn_mask=src_mask)
            dec_slf_attn_list += [dec_slf_attn] if return_attns else []

        dec_output = self.Linear(dec_output)

        if return_attns:
            return dec_output, dec_slf_attn_list
        return dec_output,