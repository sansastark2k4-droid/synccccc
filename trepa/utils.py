"""Utility functions for TREPA Loss.Handles checkpoint downloading and model loading for VideoMAE v2."""

import os
import sys
import traceback
import torch
import urllib.request
from pathlib import Path

VIDEOMAE_V2_CHECKPOINT_URL = "https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/mae-g/vit_g_hybrid_pt_1200e_ssv2_ft.pth"
DEFAULT_CKPT_PATH = "checkpoints/auxiliary/vit_g_hybrid_pt_1200e_ssv2_ft.pth"


def check_model_and_download(ckpt_path: str = DEFAULT_CKPT_PATH, url: str = VIDEOMAE_V2_CHECKPOINT_URL):
    """Check if the VideoMAE v2 checkpoint exists, download if not."""
    ckpt_path = Path(ckpt_path)
    
    if ckpt_path.exists():
        print(f"[TREPA] Checkpoint found at: {ckpt_path}")
        return str(ckpt_path)
    
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"[TREPA] Downloading VideoMAE v2 checkpoint (~1.5GB)...")
    print(f"[TREPA] URL: {url}")
    print(f"[TREPA] Destination: {ckpt_path}")
    
    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r[TREPA] Downloading: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="", flush=True)
        
        urllib.request.urlretrieve(url, str(ckpt_path), show_progress)
        print(f"\n[TREPA] Download complete!")
        
    except Exception as e:
        print(f"\n[TREPA] Error downloading checkpoint: {e}")
        print(f"[TREPA] Please download manually from: {url}")
        print(f"[TREPA] And save to: {ckpt_path}")
        raise RuntimeError(f"Failed to download VideoMAE v2 checkpoint: {e}")
    
    return str(ckpt_path)


def load_videomae_model(device: str = "cuda", ckpt_path: str = DEFAULT_CKPT_PATH, with_cp: bool = True):
    """Load VideoMAE v2 model for TREPA loss computation.
    
    Uses half precision (FP16) to reduce memory usage.
    """
    try:
        from .videomae_model import vit_giant_patch14_224
        
        ckpt_path = check_model_and_download(ckpt_path)
        
        print(f"[TREPA] Loading VideoMAE v2 model...")
        print(f"[TREPA] Checkpoint: {ckpt_path}")
        print(f"[TREPA] Gradient checkpointing: {with_cp}")
        print(f"[TREPA] Using half precision (FP16) for memory efficiency")
        
        # Create model with gradient checkpointing
        model = vit_giant_patch14_224(
            pretrained=False,
            all_frames=16,
            tubelet_size=2,
            drop_path_rate=0.0,
            with_cp=with_cp
        )
        
        print(f"[TREPA] Model architecture created, loading checkpoint...")
        
        # Load checkpoint to CPU first to avoid GPU memory spike
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'module' in checkpoint:
            state_dict = checkpoint['module']
        else:
            state_dict = checkpoint
        
        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            elif k.startswith('encoder.'):
                # Handle encoder prefix from some checkpoints
                new_state_dict[k[8:]] = v
            else:
                new_state_dict[k] = v
        
        # Clear checkpoint to free memory
        del checkpoint
        del state_dict
        
        print(f"[TREPA] Loading state dict into model...")
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        
        # Clear state dict
        del new_state_dict
        
        # Missing/unexpected keys are expected for feature extraction (head removed)
        # if missing:
        #     print(f"[TREPA] Missing keys: {len(missing)} (expected for feature extraction)")
        # if unexpected:
        #     print(f"[TREPA] Unexpected keys: {len(unexpected)}")
        
        # Convert to half precision BEFORE moving to GPU
        model = model.half()
        
        # Move to device
        print(f"[TREPA] Moving model to {device}...")
        model = model.to(device)
        model.eval()
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print(f"[TREPA] Model loaded successfully on {device}")
        
        return model
        
    except Exception as e:
        print(f"[TREPA] ERROR loading model: {e}")
        traceback.print_exc()
        raise RuntimeError(f"Failed to load VideoMAE v2 model: {e}")
