import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple, List
from einops import rearrange

try:
    from mamba_ssm import Mamba as _Mamba
    _HAS_MAMBA = True
except Exception:
    _Mamba = None
    _HAS_MAMBA = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                  kernel_size=3, padding=padding, padding_mode='circular')
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_emb = self.value_embedding(x)
        x_emb = x_emb + self.position_embedding(x_emb)
        return self.dropout(x_emb)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = query.size()
        
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)
        
        return self.w_o(context)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class Encoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, num_layers: int, 
                 dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) 
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        
        x_trend = self.avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)
        x_seasonal = x - x_trend
        
        return x_seasonal, x_trend


class TemporalProjection(nn.Module):
    def __init__(self, d_model: int, seq_len: int, pred_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.projection = nn.Linear(seq_len, pred_len)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(-1, -2)
        x = self.projection(x)
        return x.transpose(-1, -2)


class CrossChannelAttention(nn.Module):
    def __init__(self, n_vars: int, d_model: int):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.attention = MultiHeadAttention(d_model, n_heads=8)
        self.norm = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_vars, seq_len, d_model = x.shape
        
        x_reshaped = x.view(batch_size * n_vars, seq_len, d_model)
        attn_output = self.attention(x_reshaped, x_reshaped, x_reshaped)
        output = self.norm(x_reshaped + attn_output)
        
        return output.view(batch_size, n_vars, seq_len, d_model)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand_factor: int = 2,
                 dt_rank: str = "auto", d_conv: int = 4, conv_bias: bool = True,
                 bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.has_mamba = _HAS_MAMBA and (_Mamba is not None)
        if self.has_mamba:
            self.mamba = _Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand_factor,
            )
            self.fallback_gru = None
        else:
            self.mamba = None
            self.fallback_gru = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=1,
                batch_first=True
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mamba is not None:
            return self.mamba(x)
        out, _ = self.fallback_gru(x)
        return out

class MultiScaleTemporalConv(nn.Module):
    def __init__(self, d_model: int, kernel_sizes: List[int] = [3, 5, 7]):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        self.adaptive_weight = AdaptiveWeighting(d_model, len(kernel_sizes))
        self.norm = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_transposed = x.transpose(-1, -2)
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x_transposed))
            conv_outputs.append(conv_out.transpose(-1, -2))
        
        fused = self.adaptive_weight(conv_outputs)
        return self.norm(x + fused)


class AdaptiveWeighting(nn.Module):
    def __init__(self, d_model: int, n_components: int = 2):
        super().__init__()
        self.n_components = n_components
        self.weight_generator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, n_components),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        x_stacked = torch.stack(x_list, dim=-1)
        avg_features = torch.mean(x_stacked, dim=-1)
        weights = self.weight_generator(avg_features)
        weights = weights.unsqueeze(-2)
        weighted_sum = torch.sum(x_stacked * weights, dim=-1)
        return weighted_sum


class FrequencyDomainModule(nn.Module):
    def __init__(self, d_model: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.freq_filter = nn.Parameter(torch.randn(seq_len // 2 + 1, d_model))
        self.output_proj = nn.Linear(d_model, d_model)
        self.norm = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        x_freq = torch.fft.rfft(x, dim=1)
        x_filtered = x_freq * self.freq_filter.unsqueeze(0)
        x_time = torch.fft.irfft(x_filtered, n=seq_len, dim=1)
        
        output = self.output_proj(x_time)
        return self.norm(x + output)


class BiLSTMModule(nn.Module):
    def __init__(self, d_model: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            d_model, d_model // 2, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.output_proj = nn.Linear(d_model, d_model)
        self.norm = RMSNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        output = self.output_proj(lstm_out)
        return self.norm(x + output)


class UncertaintyEstimator(nn.Module):
    def __init__(self, d_model: int, c_out: int):
        super().__init__()
        self.mean_head = nn.Linear(d_model, c_out)
        self.std_head = nn.Sequential(
            nn.Linear(d_model, c_out),
            nn.Softplus()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_head(x)
        std = self.std_head(x)
        return mean, std


def time_series_augmentation(x: torch.Tensor, jitter_scale: float = 0.1, 
                           shift_scale: float = 0.1, time_warp_scale: float = 0.2) -> torch.Tensor:
    batch_size, seq_len, n_vars = x.shape
    device = x.device
    augmented_x = x.clone()
    
    if torch.rand(1).item() < 0.5:
        noise = torch.randn_like(x) * jitter_scale
        augmented_x = augmented_x + noise
    
    if torch.rand(1).item() < 0.5:
        shift = torch.randn(batch_size, 1, n_vars, device=device) * shift_scale
        augmented_x = augmented_x + shift
    
    if torch.rand(1).item() < 0.5:
        warp_factors = 1 + (torch.rand(batch_size, device=device) - 0.5) * time_warp_scale
        
        for i in range(batch_size):
            if warp_factors[i] != 1.0:
                indices = torch.linspace(0, seq_len - 1, seq_len, device=device) * warp_factors[i]
                indices = torch.clamp(indices, 0, seq_len - 1)
                
                indices_low = torch.floor(indices).long()
                indices_high = torch.ceil(indices).long()
                weight = indices - indices_low.float()
                
                indices_low = torch.clamp(indices_low, 0, seq_len - 1)
                indices_high = torch.clamp(indices_high, 0, seq_len - 1)
                
                augmented_x[i] = (1 - weight.unsqueeze(-1)) * x[i, indices_low] + \
                               weight.unsqueeze(-1) * x[i, indices_high]
    
    return augmented_x
