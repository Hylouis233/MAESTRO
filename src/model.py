import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple, Dict, Any
from einops import rearrange

from .components import (
    RMSNorm, PositionalEmbedding, TokenEmbedding, DataEmbedding,
    MultiHeadAttention, FeedForward, EncoderLayer, Encoder,
    SeriesDecomposition, TemporalProjection, CrossChannelAttention,
    MambaBlock, MultiScaleTemporalConv, AdaptiveWeighting,
    FrequencyDomainModule, BiLSTMModule, UncertaintyEstimator
)


class MAESTRO(nn.Module):
    def __init__(self,
                 enc_in: int = 7,
                 c_out: int = 1,
                 seq_len: int = 96,
                 pred_len: int = 24,
                 d_model: int = 512,
                 n_heads: int = 8,
                 e_layers: int = 3,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 decomp_kernel: int = 25,
                 use_cross_channel_attn: bool = False,
                 use_decomp: bool = True,
                 use_mamba: bool = True,
                 use_freq: bool = True,
                 use_multiscale: bool = True,
                 use_lstm: bool = False,
                 lstm_layers: int = 3,
                 estimate_uncertainty: bool = True,
                 debug: bool = False):        
        super(MAESTRO, self).__init__()
        
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        
        if estimate_uncertainty and c_out <= 0:
            raise ValueError("c_out must be positive when uncertainty estimation is enabled")
        self.enc_in = enc_in
        self.pred_len = pred_len
        self.seq_len = seq_len
        self.c_out = c_out
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.decomp_kernel = decomp_kernel
        self.use_decomp = use_decomp
        self.use_cross_channel_attn = use_cross_channel_attn
        self.use_mamba = use_mamba
        self.use_freq = use_freq
        self.use_multiscale = use_multiscale
        self.use_lstm = use_lstm
        self.lstm_layers = lstm_layers
        self.estimate_uncertainty = estimate_uncertainty
        self.debug = debug
        
        self._build_embedding_layers(enc_in, d_model, dropout)
        self._build_decomposition_layers(use_decomp, decomp_kernel)
        self._build_encoder_layers(d_model, n_heads, e_layers, d_ff, dropout)
        self._build_enhancement_modules(use_mamba, use_multiscale, use_freq, use_lstm, 
                                      d_model, seq_len, lstm_layers, dropout)
        self._build_attention_layers(use_cross_channel_attn, use_decomp, enc_in, d_model)
        self._build_projection_layers(d_model, seq_len, pred_len, enc_in, c_out)
        self._build_uncertainty_estimator(estimate_uncertainty, d_model, c_out)
        
        self._initialize_weights()
    
    def _build_embedding_layers(self, enc_in: int, d_model: int, dropout: float):
        self.enc_embedding = DataEmbedding(c_in=enc_in, d_model=d_model, dropout=dropout)
    
    def _build_decomposition_layers(self, use_decomp: bool, decomp_kernel: int):
        if use_decomp:
            self.decomp = SeriesDecomposition(kernel_size=decomp_kernel)
        else:
            self.decomp = None
    
    def _build_encoder_layers(self, d_model: int, n_heads: int, e_layers: int, 
                            d_ff: int, dropout: float):
        if self.use_decomp:
            self.seasonal_encoder = Encoder(d_model, n_heads, d_ff, e_layers, dropout)
            self.trend_encoder = Encoder(d_model, n_heads, d_ff, e_layers, dropout)
        else:
            self.encoder = Encoder(d_model, n_heads, d_ff, e_layers, dropout)
    
    def _build_enhancement_modules(self, use_mamba: bool, use_multiscale: bool, 
                                 use_freq: bool, use_lstm: bool, d_model: int, 
                                 seq_len: int, lstm_layers: int, dropout: float):
        if use_mamba:
            self.mamba = MambaBlock(d_model)
        else:
            self.mamba = None
        
        if use_multiscale:
            self.multiscale_conv = MultiScaleTemporalConv(d_model)
        else:
            self.multiscale_conv = None
        
        if use_freq:
            self.freq_module = FrequencyDomainModule(d_model, seq_len)
        else:
            self.freq_module = None
        
        if use_lstm:
            self.lstm_module = BiLSTMModule(d_model, lstm_layers, dropout)
        else:
            self.lstm_module = None
    
    def _build_attention_layers(self, use_cross_channel_attn: bool, use_decomp: bool, 
                              enc_in: int, d_model: int):
        if use_decomp:
            self.adaptive_fusion = AdaptiveWeighting(d_model, n_components=2)
        
        if use_cross_channel_attn:
            self.cross_attention = CrossChannelAttention(enc_in, d_model)
    
    def _build_projection_layers(self, d_model: int, seq_len: int, pred_len: int, 
                               enc_in: int, c_out: int):
        self.temporal_proj = TemporalProjection(d_model, seq_len, pred_len)
        
        if self.use_cross_channel_attn:
            input_dim = enc_in * d_model
        else:
            input_dim = d_model
            
        final_out_dim = c_out * 2 if self.estimate_uncertainty else c_out
        self.output_proj = nn.Linear(input_dim, final_out_dim)
        
        self.feature_to_input_projection = nn.Linear(d_model, enc_in)
    
    def _build_uncertainty_estimator(self, estimate_uncertainty: bool, 
                                   d_model: int, c_out: int):
        if estimate_uncertainty:
            if self.use_cross_channel_attn:
                uncertainty_input_dim = self.enc_in * d_model
            else:
                uncertainty_input_dim = self.pred_len * d_model
            self.uncertainty_estimator = UncertaintyEstimator(uncertainty_input_dim, c_out)
        else:
            self.uncertainty_estimator = None
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                
    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        batch_size = x_enc.shape[0]
        
        if self.training:
            x_enc = self._apply_data_augmentation(x_enc)
        
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        
        if self.use_decomp:
            enc_out = self._forward_with_decomposition(x_enc, batch_size)
        else:
            enc_out = self._forward_without_decomposition(x_enc, batch_size)
        
        if self.use_cross_channel_attn:
            dec_out = self._process_cross_attention(enc_out, batch_size)
        else:
            dec_out = self._process_direct_projection(enc_out, batch_size)
        
        dec_out = self._denormalize_output(dec_out, stdev, means)
        
        if self.estimate_uncertainty and not self.training:
            return self._handle_uncertainty_output(dec_out, stdev, means)
        
        return dec_out
    
    def _apply_data_augmentation(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < 0.5:
            noise = torch.randn_like(x) * 0.01
            x = x + noise
        return x
        
    def _forward_with_decomposition(self, x_enc: torch.Tensor, batch_size: int) -> torch.Tensor:
        if self.decomp is not None:
            seasonal, trend = self.decomp(x_enc)
        else:
            mid_point = x_enc.size(1) // 2
            seasonal = x_enc[:, :mid_point, :]
            trend = x_enc[:, mid_point:, :]
            if seasonal.size(1) != trend.size(1):
                if seasonal.size(1) < trend.size(1):
                    pad_size = trend.size(1) - seasonal.size(1)
                    seasonal = F.pad(seasonal, (0, 0, 0, pad_size))
                else:
                    pad_size = seasonal.size(1) - trend.size(1)
                    trend = F.pad(trend, (0, 0, 0, pad_size))
        
        seasonal_emb = self.enc_embedding(seasonal)
        trend_emb = self.enc_embedding(trend)
        
        seasonal_out = self.seasonal_encoder(seasonal_emb)
        trend_out = self.trend_encoder(trend_emb)
        
        components = [seasonal_out, trend_out]
        enhanced_components = []
        
        for comp in components:
            enhanced_comp = comp
            
            if self.mamba is not None:
                enhanced_comp = enhanced_comp + self.mamba(enhanced_comp)
            
            if self.multiscale_conv is not None:
                enhanced_comp = enhanced_comp + self.multiscale_conv(enhanced_comp)
            
            if self.freq_module is not None:
                enhanced_comp = enhanced_comp + self.freq_module(enhanced_comp)
            
            if self.lstm_module is not None:
                enhanced_comp = enhanced_comp + self.lstm_module(enhanced_comp)
            
            enhanced_components.append(enhanced_comp)
        
        enc_out = self.adaptive_fusion(enhanced_components)
        
        return enc_out
    
    def _forward_without_decomposition(self, x_enc: torch.Tensor, batch_size: int) -> torch.Tensor:
        enc_emb = self.enc_embedding(x_enc)
        enc_out = self.encoder(enc_emb)
        
        if self.mamba is not None:
            enc_out = enc_out + self.mamba(enc_out)
        
        if self.multiscale_conv is not None:
            enc_out = enc_out + self.multiscale_conv(enc_out)
        
        if self.freq_module is not None:
            enc_out = enc_out + self.freq_module(enc_out)
        
        if self.lstm_module is not None:
            enc_out = enc_out + self.lstm_module(enc_out)
        
        return enc_out
        
    def _process_cross_attention(self, enc_out: torch.Tensor, batch_size: int) -> torch.Tensor:
        enc_out = enc_out.view(batch_size, 1, self.seq_len, -1)
        enc_out = enc_out.repeat(1, self.enc_in, 1, 1)
        
        enc_out = self.cross_attention(enc_out)
        
        enc_out = enc_out.reshape(batch_size * self.enc_in, self.seq_len, -1)
        
        dec_out = self.temporal_proj(enc_out)
        
        dec_out = dec_out.view(batch_size, self.enc_in, self.pred_len, -1)
        dec_out = dec_out.transpose(1, 2).contiguous()
        dec_out = dec_out.view(batch_size, self.pred_len, -1)
        
        if self.estimate_uncertainty and self.uncertainty_estimator is not None:
            mean, std = self.uncertainty_estimator(dec_out)
            dec_out = torch.cat([mean, std], dim=-1)
        else:
            dec_out = self.output_proj(dec_out)
        
        return dec_out
        
    def _process_direct_projection(self, enc_out: torch.Tensor, batch_size: int) -> torch.Tensor:
        dec_out = self.temporal_proj(enc_out)
        
        if self.estimate_uncertainty and self.uncertainty_estimator is not None:
            mean, std = self.uncertainty_estimator(dec_out)
            dec_out = torch.cat([mean, std], dim=-1)
        else:
            dec_out = self.output_proj(dec_out)
        
        return dec_out
    
    def _denormalize_output(self, dec_out: torch.Tensor, stdev: torch.Tensor, 
                          means: torch.Tensor) -> torch.Tensor:
        try:
            batch_size = dec_out.shape[0]
            
            if stdev.shape[0] != batch_size:
                if stdev.shape[0] < batch_size:
                    repeat_factor = (batch_size // stdev.shape[0]) + 1
                    stdev = stdev.repeat(repeat_factor, 1, 1)[:batch_size]
                    means = means.repeat(repeat_factor, 1, 1)[:batch_size]
                else:
                    stdev = stdev[:batch_size]
                    means = means[:batch_size]
            
            target_feature_idx = 0
            
            if stdev.shape[1] >= self.pred_len:
                stdev_slice = stdev[:, -self.pred_len:, target_feature_idx:target_feature_idx+1]
                means_slice = means[:, -self.pred_len:, target_feature_idx:target_feature_idx+1]
            else:
                stdev_slice = stdev[:, -1:, target_feature_idx:target_feature_idx+1].expand(-1, self.pred_len, -1)
                means_slice = means[:, -1:, target_feature_idx:target_feature_idx+1].expand(-1, self.pred_len, -1)
            
            if self.estimate_uncertainty:
                if dec_out.shape[-1] % 2 == 0:
                    mean_part = dec_out[..., :dec_out.shape[-1]//2]
                    std_part = dec_out[..., dec_out.shape[-1]//2:]
                    
                    if mean_part.shape[-1] == 1:
                        mean_part = mean_part * stdev_slice + means_slice
                    else:
                        mean_target = mean_part[..., :1]
                        mean_target = mean_target * stdev_slice + means_slice
                        if mean_part.shape[-1] > 1:
                            other_features = mean_part[..., 1:]
                            mean_part = torch.cat([mean_target, other_features], dim=-1)
                        else:
                            mean_part = mean_target
                    
                    dec_out = torch.cat([mean_part, std_part], dim=-1)
                else:
                    if dec_out.shape[-1] == 1:
                        dec_out = dec_out * stdev_slice + means_slice
                    else:
                        target_part = dec_out[..., :1]
                        target_part = target_part * stdev_slice + means_slice
                        if dec_out.shape[-1] > 1:
                            other_parts = dec_out[..., 1:]
                            dec_out = torch.cat([target_part, other_parts], dim=-1)
                        else:
                            dec_out = target_part
            else:
                expected_output_dim = self.c_out
                
                if dec_out.shape[-1] == 1:
                    dec_out = dec_out * stdev_slice + means_slice
                else:
                    target_part = dec_out[..., :1]
                    target_part = target_part * stdev_slice + means_slice
                    
                    if dec_out.shape[-1] > 1:
                        other_parts = dec_out[..., 1:]
                        dec_out = torch.cat([target_part, other_parts], dim=-1)
                    else:
                        dec_out = target_part
            
            return dec_out
            
        except Exception:
            return dec_out
    
    def _handle_uncertainty_output(self, dec_out: torch.Tensor, stdev: torch.Tensor, 
                                 means: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if dec_out.shape[-1] % 2 == 0:
            mean = dec_out[..., :dec_out.shape[-1]//2]
            std = dec_out[..., dec_out.shape[-1]//2:]
            return mean, std
        else:
            return dec_out, torch.zeros_like(dec_out)
    
    def get_model_info(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'model_name': 'MAESTRO',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'config': {
                'enc_in': self.enc_in,
                'c_out': self.c_out,
                'seq_len': self.seq_len,
                'pred_len': self.pred_len,
                'd_model': self.d_model,
                'n_heads': self.n_heads,
                'e_layers': self.e_layers,
                'd_ff': self.d_ff,
                'dropout': self.dropout,
                'decomp_kernel': self.decomp_kernel,
                'use_decomp': self.use_decomp,
                'use_cross_channel_attn': self.use_cross_channel_attn,
                'use_mamba': self.use_mamba,
                'use_freq': self.use_freq,
                'use_multiscale': self.use_multiscale,
                'use_lstm': self.use_lstm,
                'lstm_layers': self.lstm_layers,
                'estimate_uncertainty': self.estimate_uncertainty,
                'debug': self.debug
            }
        }


def create_model(config: Dict[str, Any]) -> MAESTRO:
    return MAESTRO(**config)


MODEL_CONFIGS = {
    'small': {
        'd_model': 128,
        'n_heads': 4,
        'e_layers': 2,
        'd_ff': 256,
        'use_mamba': False,
        'use_freq': False,
        'use_multiscale': False,
        'use_lstm': False,
        'estimate_uncertainty': False
    },
    'medium': {
        'd_model': 256,
        'n_heads': 8,
        'e_layers': 3,
        'd_ff': 512,
        'use_mamba': True,
        'use_freq': True,
        'use_multiscale': True,
        'use_lstm': False,
        'estimate_uncertainty': True
    },
    'large': {
        'd_model': 512,
        'n_heads': 8,
        'e_layers': 4,
        'd_ff': 1024,
        'use_mamba': True,
        'use_freq': True,
        'use_multiscale': True,
        'use_lstm': True,
        'estimate_uncertainty': True
    }
}


def get_model_config(size: str = 'medium', **kwargs) -> Dict[str, Any]:
    if size not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model size: {size}. Available sizes: {list(MODEL_CONFIGS.keys())}")
    
    config = MODEL_CONFIGS[size].copy()
    config.update(kwargs)
    return config
