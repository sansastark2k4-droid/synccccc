"""
VideoMAE v2 ViT-Giant Model for TREPA Loss
Adapted from: https://github.com/OpenGVLab/VideoMAEv2
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from functools import partial
import numpy as np


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Flash Attention (PyTorch 2.0+)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = attn.transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, drop=0.0, 
                 attn_drop=0.0, drop_path=0.0, init_values=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, 
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)
        if init_values is not None and init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
            self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x):
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class PatchEmbed3D(nn.Module):
    """3D Video Patch Embedding using Conv3D"""
    def __init__(self, img_size=224, patch_size=14, in_chans=3, embed_dim=768, 
                 num_frames=16, tubelet_size=2):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        
        # Number of patches
        self.num_patches = (num_frames // tubelet_size) * (img_size // patch_size) ** 2
        
        # 3D Convolution for spatio-temporal patch embedding
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x):
        # x: (B, C, T, H, W)
        # Output: (B, num_patches, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VideoMAEv2(nn.Module):
    """VideoMAE v2 ViT-Giant for feature extraction"""
    
    def __init__(
        self,
        img_size=224,
        patch_size=14,
        in_chans=3,
        embed_dim=1408,        # ViT-Giant
        depth=40,              # 40 transformer blocks
        num_heads=16,
        mlp_ratio=48/11,       # ~4.36
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.3,
        num_frames=16,
        tubelet_size=2,
        with_cp=False,         # Gradient checkpointing
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.with_cp = with_cp
        self.tubelet_size = tubelet_size
        
        # Patch embedding
        self.patch_embed = PatchEmbed3D(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
        )
        num_patches = self.patch_embed.num_patches
        
        # Positional embedding (sinusoidal)
        self.pos_embed = self._get_sinusoid_encoding(num_patches, embed_dim)
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Transformer blocks with stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ])
        
        # Final normalization
        self.fc_norm = nn.LayerNorm(embed_dim)
        
        self._init_weights()
    
    def _get_sinusoid_encoding(self, n_position, d_hid):
        """Sinusoidal positional encoding"""
        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) 
                    for hid_j in range(d_hid)]
        
        sinusoid_table = np.array([get_position_angle_vec(pos_i) 
                                   for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
        
        return nn.Parameter(
            torch.tensor(sinusoid_table, dtype=torch.float).unsqueeze(0),
            requires_grad=False
        )
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    
    def interpolate_pos_encoding(self, T):
        """Interpolate positional encoding for different temporal lengths"""
        base_T = 8  # Base temporal patches
        t0 = T // self.tubelet_size
        if base_T == t0:
            return self.pos_embed
        
        dim = self.pos_embed.shape[-1]
        patch_pos_embed = self.pos_embed.permute(0, 2, 1).reshape(1, dim, 8, 16, 16)
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            scale_factor=(t0 / base_T, 1, 1),
            mode="trilinear",
        )
        patch_pos_embed = patch_pos_embed.reshape(1, dim, -1).permute(0, 2, 1)
        return patch_pos_embed

    def forward_features(self, x):
        """
        Extract features from video.
        
        Args:
            x: (B, C, T, H, W) video tensor, pixel range [0, 1]
               T must be 16, H and W must be 224
        
        Returns:
            features: (B, embed_dim) = (B, 1408) L2-normalizable features
        """
        B = x.size(0)
        T = x.size(2)
        
        # Patch embedding: (B, 3, 16, 224, 224) -> (B, 2048, 1408)
        x = self.patch_embed(x)
        
        # Add positional encoding
        pos_embed = self.interpolate_pos_encoding(T)
        x = x + pos_embed.expand(B, -1, -1).type_as(x)
        x = self.pos_drop(x)
        
        # Transformer blocks
        for blk in self.blocks:
            if self.with_cp and self.training:
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        
        # Mean pooling over all patches: (B, 2048, 1408) -> (B, 1408)
        x = self.fc_norm(x.mean(dim=1))
        
        return x


def load_videomae_model(device, ckpt_path, with_cp=False):
    """Load VideoMAE v2 ViT-Giant model"""
    model = VideoMAEv2(
        img_size=224,
        patch_size=14,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48/11,
        qkv_bias=True,
        drop_path_rate=0.3,
        num_frames=16,
        tubelet_size=2,
        with_cp=with_cp,
    )
    
    # Load checkpoint
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for key in ["model", "module"]:
            if key in ckpt:
                ckpt = ckpt[key]
                break
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        print(f"[VideoMAE] Loaded checkpoint from {ckpt_path}")
        if missing:
            print(f"[VideoMAE] Missing keys: {len(missing)}")
        if unexpected:
            print(f"[VideoMAE] Unexpected keys: {len(unexpected)}")
    else:
        print(f"[VideoMAE] Warning: No checkpoint loaded, using random weights")
    
    return model.to(device)


# Need to import os for the checkpoint loading
import os
