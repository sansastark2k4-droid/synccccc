"""
VideoMAE v2 Vision Transformer Giant (ViT-G) Implementation

Based on the VideoMAE v2 architecture for temporal feature extraction.
Used for computing TREPA (Temporal Realistic Motion Perceptual Assessment) Loss.

Architecture:
- ViT-G: 40 transformer blocks, 1408 embedding dimension, 16 attention heads
- 3D patch embedding with tubelet_size=2 (groups 2 frames)
- Input: (B, 3, 16, 224, 224) video tensor
- Output: (B, 1408) mean-pooled features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import math

try:
    import torch.utils.checkpoint as cp
except ImportError:
    cp = None


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 174,
        'input_size': (3, 16, 224, 224),
        'pool_size': None,
        'crop_pct': 0.9,
        'interpolation': 'bicubic',
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        **kwargs
    }


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    
    def __init__(self, drop_prob=0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    """MLP as used in Vision Transformer."""
    
    def __init__(self, in_features, hidden_features=None, out_features=None, 
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Multi-head self-attention."""
    
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """Transformer block with attention and MLP."""
    
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., 
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, 
                       act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """3D Video Patch Embedding using 3D convolution."""
    
    def __init__(self, img_size=224, patch_size=14, in_chans=3, embed_dim=1408, 
                 num_frames=16, tubelet_size=2):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        
        # Spatial patches
        self.num_patches_per_frame = (img_size // patch_size) ** 2
        # Temporal patches
        self.num_temporal_patches = num_frames // tubelet_size
        # Total patches
        self.num_patches = self.num_patches_per_frame * self.num_temporal_patches
        
        # 3D convolution for patch embedding
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size)
        )

    def forward(self, x):
        # x: (B, C, T, H, W) -> (B, embed_dim, T', H', W')
        x = self.proj(x)
        # Flatten: (B, embed_dim, T', H', W') -> (B, num_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for Video (VideoMAE v2 ViT-G architecture).
    """
    
    def __init__(self, img_size=224, patch_size=14, in_chans=3, num_classes=174,
                 embed_dim=1408, depth=40, num_heads=16, mlp_ratio=48/11,
                 qkv_bias=True, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.3,
                 norm_layer=nn.LayerNorm, all_frames=16, tubelet_size=2,
                 use_mean_pooling=True, with_cp=False):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.tubelet_size = tubelet_size
        self.patch_size = patch_size
        self.all_frames = all_frames
        self.with_cp = with_cp
        
        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, num_frames=all_frames, tubelet_size=tubelet_size
        )
        num_patches = self.patch_embed.num_patches
        
        # Positional encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], norm_layer=norm_layer
            )
            for i in range(depth)
        ])
        
        # Final normalization
        self.use_mean_pooling = use_mean_pooling
        if use_mean_pooling:
            self.fc_norm = norm_layer(embed_dim)
        else:
            self.norm = norm_layer(embed_dim)
        
        # Classification head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights_module)
    
    def _init_weights_module(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def interpolate_pos_encoding(self, num_frames):
        """Interpolate positional encoding for different number of frames."""
        N = self.pos_embed.shape[1]
        npatch_per_frame = (self.patch_embed.img_size // self.patch_size) ** 2
        num_temporal = num_frames // self.tubelet_size
        npatch = npatch_per_frame * num_temporal
        
        if npatch == N:
            return self.pos_embed
        
        pos_embed = self.pos_embed.reshape(
            1, self.all_frames // self.tubelet_size, npatch_per_frame, -1
        )
        pos_embed = pos_embed.permute(0, 3, 1, 2)
        pos_embed = F.interpolate(
            pos_embed, size=(num_temporal, npatch_per_frame),
            mode='bilinear', align_corners=False
        )
        pos_embed = pos_embed.permute(0, 2, 3, 1)
        pos_embed = pos_embed.reshape(1, -1, self.embed_dim)
        
        return pos_embed
    
    def forward_features(self, x):
        """Extract features from video tensor."""
        B = x.size(0)
        T = x.size(2)
        
        x = self.patch_embed(x)
        pos_embed = self.interpolate_pos_encoding(T)
        x = x + pos_embed.expand(B, -1, -1).type_as(x).to(x.device)
        x = self.pos_drop(x)
        
        for blk in self.blocks:
            if self.with_cp and cp is not None:
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        
        if self.use_mean_pooling:
            return self.fc_norm(x.mean(1))
        else:
            return self.norm(x[:, 0])
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


def vit_giant_patch14_224(pretrained=False, **kwargs):
    """ViT-Giant model for VideoMAE v2."""
    model = VisionTransformer(
        patch_size=14,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48/11,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs
    )
    return model
