"""
TREPA Loss Implementation
Temporal REalistic Motion Perceptual Assessment Loss

EXACT INPUT SPECIFICATION (from reference implementations):
- Input Shape: (B, C, F, H, W) = (B, 3, 16, H, W)
- Pixel Range: [-1.0, 1.0] (float)
- Channel Order: RGB (not BGR)
- Internal Processing: Resize to 224x224, normalize [-1, 1] → [0, 1]
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from .videomae.model import load_videomae_model


def validate_trepa_input(video: torch.Tensor, name: str = "video", strict: bool = False):
    """
    Validate that a tensor is correct for TREPA loss.
    
    Args:
        video: Input tensor to validate
        name: Name for error messages
        strict: If True, raise errors; if False, print warnings
    """
    errors = []
    
    # Check dimensions
    if video.dim() != 5:
        errors.append(f"{name} must be 5D (B, C, F, H, W), got {video.dim()}D")
    else:
        B, C, F, H, W = video.shape
        
        # Check channels (RGB)
        if C != 3:
            errors.append(f"{name} must have 3 channels (RGB), got {C}")
        
        # Check frames
        if F != 16:
            errors.append(f"{name} must have exactly 16 frames, got {F}")
        
        # Check pixel range (should be [-1, 1])
        if video.min() < -1.1 or video.max() > 1.1:
            errors.append(f"{name} pixel range [{video.min():.2f}, {video.max():.2f}] outside [-1, 1]")
    
    # Check dtype
    if video.dtype not in [torch.float16, torch.float32]:
        errors.append(f"{name} must be float16 or float32, got {video.dtype}")
    
    if errors:
        if strict:
            raise ValueError("\n".join(errors))
        else:
            for error in errors:
                print(f"[TREPA Warning] {error}")
    
    return len(errors) == 0


class TREPALoss:
    """
    TREPA (Temporal REalistic Motion Perceptual Assessment) Loss
    
    Measures temporal consistency by comparing VideoMAE v2 features
    between generated and ground truth videos.
    
    EXACT INPUT FORMAT:
    - Shape: (B, 3, 16, H, W) where H, W can be any size (resized internally to 224)
    - Pixel Range: [-1.0, 1.0]
    - Channel Order: RGB
    """
    
    def __init__(
        self,
        device="cuda",
        ckpt_path="checkpoints/vit_g_hybrid_pt_1200e_ssv2_ft.pth",
        with_cp=False,
    ):
        """
        Args:
            device: "cuda" or "cpu"
            ckpt_path: Path to VideoMAE v2 checkpoint
            with_cp: Enable gradient checkpointing (saves VRAM, slower)
        """
        # Load frozen VideoMAE model
        self.model = load_videomae_model(device, ckpt_path, with_cp)
        self.model.eval()
        self.model.to(dtype=torch.float16)
        self.model.requires_grad_(False)  # IMPORTANT: Freeze weights
        self.device = device

    def __call__(self, videos_fake: torch.Tensor, videos_real: torch.Tensor) -> torch.Tensor:
        """
        Compute TREPA loss.
        
        EXACT INPUT SPECIFICATION:
        - videos_fake: (B, C, F, H, W) = (B, 3, 16, H, W) - generated video, pixels in [-1, 1]
        - videos_real: (B, C, F, H, W) = (B, 3, 16, H, W) - ground truth video, pixels in [-1, 1]
        
        INTERNAL PROCESSING:
        1. Reshape for spatial operations: (B, C, F, H, W) → (B*F, C, H, W)
        2. Resize to 224x224 (bicubic)
        3. Reshape back: (B*F, C, H, W) → (B, C, F, H, W)
        4. Normalize: [-1, 1] → [0, 1] using (x / 2 + 0.5).clamp(0, 1)
        5. Extract VideoMAE features
        6. L2 normalize features
        7. Compute MSE loss
        
        Returns:
            loss: Scalar tensor with gradient connection to videos_fake
        """
        num_frames = videos_fake.shape[2]
        
        # ===== STEP 1: Reshape for spatial interpolation =====
        # (B, C, F, H, W) -> (B*F, C, H, W)
        videos_fake_2d = rearrange(videos_fake.clone(), "b c f h w -> (b f) c h w")
        videos_real_2d = rearrange(videos_real.clone(), "b c f h w -> (b f) c h w")

        # ===== STEP 2: Resize to 224x224 =====
        videos_fake_2d = F.interpolate(videos_fake_2d, size=(224, 224), mode="bicubic", align_corners=False)
        videos_real_2d = F.interpolate(videos_real_2d, size=(224, 224), mode="bicubic", align_corners=False)

        # ===== STEP 3: Reshape back to video =====
        # (B*F, C, H, W) -> (B, C, F, H, W)
        videos_fake_resized = rearrange(videos_fake_2d, "(b f) c h w -> b c f h w", f=num_frames)
        videos_real_resized = rearrange(videos_real_2d, "(b f) c h w -> b c f h w", f=num_frames)

        # ===== STEP 4: Normalize from [-1, 1] to [0, 1] (EXACT SPEC) =====
        # This is the critical step from the reference implementations
        videos_fake_resized = (videos_fake_resized / 2 + 0.5).clamp(0, 1)
        videos_real_resized = (videos_real_resized / 2 + 0.5).clamp(0, 1)

        # ===== STEP 5: Extract features =====
        # Convert to float16 for model
        videos_fake_resized = videos_fake_resized.to(self.device, dtype=torch.float16)
        videos_real_resized = videos_real_resized.to(self.device, dtype=torch.float16)
        
        with torch.no_grad():
            feats_fake = self.model.forward_features(videos_fake_resized)  # (B, 1408)
            feats_real = self.model.forward_features(videos_real_resized)  # (B, 1408)

        # ===== STEP 6: L2 normalize =====
        feats_fake = F.normalize(feats_fake.float(), p=2, dim=1)
        feats_real = F.normalize(feats_real.float(), p=2, dim=1)

        # ===== STEP 7: MSE loss =====
        return F.mse_loss(feats_fake, feats_real)


def reshape_for_trepa(frames_tensor, batch_size, clip_length, normalize_from_01=True):
    """
    Reshape flat frames tensor to video format for TREPA.
    
    EXACT PREPROCESSING (matching simple_trepa_demo.py and trepa_gradual_loss.py):
    - Input: [batch_size * clip_length, C, H, W] in [0, 1] range (from dataset)
    - Output: [batch_size, C, clip_length, H, W] in [-1, 1] range (for TREPA)
    
    Args:
        frames_tensor: [batch_size * clip_length, C, H, W] - flattened frames
        batch_size: Number of samples in batch
        clip_length: Number of frames per sample (must be 16 for TREPA)
        normalize_from_01: If True, convert [0, 1] → [-1, 1] (default True for dataset output)
    
    Returns:
        [batch_size, C, clip_length, H, W] - video format for TREPA in [-1, 1] range
    """
    C, H, W = frames_tensor.shape[1], frames_tensor.shape[2], frames_tensor.shape[3]
    
    # Reshape: [batch*frames, C, H, W] -> [frames, batch, C, H, W] -> [batch, C, frames, H, W]
    video = frames_tensor.view(clip_length, batch_size, C, H, W)
    video = video.permute(1, 2, 0, 3, 4)  # [batch, C, frames, H, W]
    
    # Convert from [0, 1] to [-1, 1] (EXACT SPEC: TREPA expects [-1, 1] input)
    # Formula: x * 2 - 1 converts [0, 1] → [-1, 1]
    if normalize_from_01:
        video = video * 2 - 1
    
    return video
