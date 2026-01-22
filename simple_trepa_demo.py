"""
Simple script to:
1. Take a video
2. Extract faces from 16 frames using torchlm (FaceBoxesV2 + PIPNet)
3. Jumble frames to create a "fake" video with temporal inconsistency
4. Calculate TREPA loss between original and jumbled
5. Print the values
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import argparse
import os

# Face detection using torchlm
import torchlm
from torchlm.tools import faceboxesv2
from torchlm.models import pipnet

from einops import rearrange
from trepa.utils import load_videomae_model, check_model_and_download

# Path to PIPNet model weights
PIPNET_WEIGHTS_PATH = "/app/data/models/lipsync/pipnet_resnet18_10x68x32x256_300w.pth"
PIPNET_WEIGHTS_LOCAL = "checkpoints/pipnet_resnet18_10x68x32x256_300w.pth"


class TREPALoss:
    """TREPA Loss using VideoMAE v2 model."""
    
    def __init__(
        self,
        device="cuda",
        ckpt_path="checkpoints/auxiliary/vit_g_hybrid_pt_1200e_ssv2_ft.pth",
        with_cp=False,
    ):
        check_model_and_download(ckpt_path)
        self.model = load_videomae_model(device, ckpt_path, with_cp).eval().to(dtype=torch.float16)
        self.model.requires_grad_(False)
        self.device = device

    def __call__(self, videos_fake, videos_real):
        batch_size = videos_fake.shape[0]
        num_frames = videos_fake.shape[2]
        
        # Reshape: (B, C, F, H, W) -> (B*F, C, H, W)
        videos_fake = rearrange(videos_fake.clone(), "b c f h w -> (b f) c h w")
        videos_real = rearrange(videos_real.clone(), "b c f h w -> (b f) c h w")

        # Resize to 224x224
        videos_fake = F.interpolate(videos_fake, size=(224, 224), mode="bicubic")
        videos_real = F.interpolate(videos_real, size=(224, 224), mode="bicubic")

        # Reshape back: (B*F, C, H, W) -> (B, C, F, H, W)
        videos_fake = rearrange(videos_fake, "(b f) c h w -> b c f h w", f=num_frames)
        videos_real = rearrange(videos_real, "(b f) c h w -> b c f h w", f=num_frames)

        # Normalize from [-1, 1] to [0, 1]
        videos_fake = (videos_fake / 2 + 0.5).clamp(0, 1)
        videos_real = (videos_real / 2 + 0.5).clamp(0, 1)

        # Move to device and convert to float16
        videos_fake = videos_fake.to(self.device, dtype=torch.float16)
        videos_real = videos_real.to(self.device, dtype=torch.float16)

        # Extract features using VideoMAE v2
        with torch.no_grad():
            feats_fake = self.model.forward_features(videos_fake)
            feats_real = self.model.forward_features(videos_real)

        # L2 normalize features
        feats_fake = F.normalize(feats_fake.float(), p=2, dim=1)
        feats_real = F.normalize(feats_real.float(), p=2, dim=1)

        # MSE loss between normalized features
        return F.mse_loss(feats_fake, feats_real)


class FaceExtractor:
    """Face extractor using torchlm (FaceBoxesV2 + PIPNet)."""
    
    def __init__(self, device="cuda", pipnet_path=None):
        self.device = device
        self._initialized = False
        
        if pipnet_path and os.path.exists(pipnet_path):
            self.pipnet_path = pipnet_path
        elif os.path.exists(PIPNET_WEIGHTS_PATH):
            self.pipnet_path = PIPNET_WEIGHTS_PATH
        elif os.path.exists(PIPNET_WEIGHTS_LOCAL):
            self.pipnet_path = PIPNET_WEIGHTS_LOCAL
        else:
            self.pipnet_path = None
            print("[WARNING] PIPNet weights not found. Will use OpenCV fallback.")
    
    def setup(self):
        if self._initialized:
            return
        
        if self.pipnet_path is None:
            print("[FaceExtractor] Using OpenCV Haar Cascade fallback")
            self._use_torchlm = False
            self._initialized = True
            return
            
        print(f"[FaceExtractor] Initializing torchlm with device: {self.device}")
        print(f"[FaceExtractor] PIPNet weights: {self.pipnet_path}")
        
        try:
            torchlm.runtime.bind(faceboxesv2(device=self.device))
            pipnet_model = pipnet(
                backbone="resnet18",
                pretrained=False,
                num_nb=10,
                num_lms=68,
                net_stride=32,
                input_size=256,
                meanface_type="300w",
                backbone_pretrained=False,
                map_location=self.device,
            )
            state_dict = torch.load(self.pipnet_path, map_location=self.device)
            pipnet_model.load_state_dict(state_dict)
            torchlm.runtime.bind(pipnet_model)
            
            self._use_torchlm = True
            print("[FaceExtractor] torchlm initialized successfully")
        except Exception as e:
            print(f"[FaceExtractor] Failed to initialize torchlm: {e}")
            self._use_torchlm = False
        
        self._initialized = True
    
    def detect_face(self, frame, confidence_threshold=0.75):
        if not self._initialized:
            self.setup()
        
        if self._use_torchlm:
            return self._detect_face_torchlm(frame, confidence_threshold)
        else:
            return self._detect_face_opencv(frame)
    
    def _detect_face_torchlm(self, frame, confidence_threshold=0.75):
        landmarks, bboxes = torchlm.runtime.forward(frame)
        
        if len(bboxes) < 1:
            return None, None
        
        face_sizes = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        mask_confidence = bboxes[:, 4] >= confidence_threshold
        
        if not np.any(mask_confidence):
            mask_confidence = bboxes[:, 4] >= 0.5
            if not np.any(mask_confidence):
                return None, None
        
        filtered_bboxes = bboxes[mask_confidence]
        filtered_sizes = face_sizes[mask_confidence]
        
        idx = np.argmax(filtered_sizes)
        bbox = filtered_bboxes[idx][:4].astype(int)
        
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        padding = int(max(w, h) * 0.3)
        
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(frame.shape[1], x2 + padding)
        y2 = min(frame.shape[0], y2 + padding)
        
        face_crop = frame[y1:y2, x1:x2]
        return face_crop, [x1, y1, x2, y2]
    
    def _detect_face_opencv(self, frame):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None, None
        
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        padding = int(max(w, h) * 0.3)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        face_crop = frame[y1:y2, x1:x2]
        return face_crop, [x1, y1, x2, y2]


def extract_faces_from_video(video_path, face_extractor, num_frames=16, target_size=224):
    """Extract faces from video frames and return as tensor."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"  Video info: {total_frames} frames, {fps:.2f} FPS")
    
    if total_frames >= num_frames:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:
        frame_indices = np.array(list(range(total_frames)) * (num_frames // total_frames + 1))[:num_frames]
    
    faces = []
    frames_with_face = 0
    
    print(f"  Extracting faces from {num_frames} frames...")
    
    for i, idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            faces.append(np.zeros((target_size, target_size, 3), dtype=np.uint8))
            continue
        
        face, bbox = face_extractor.detect_face(frame)
        
        if face is not None and face.size > 0:
            face_resized = cv2.resize(face, (target_size, target_size))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            faces.append(face_rgb)
            frames_with_face += 1
            print(f"    Frame {i+1}/{num_frames} (idx={idx}): Face detected ✓")
        else:
            faces.append(np.zeros((target_size, target_size, 3), dtype=np.uint8))
            print(f"    Frame {i+1}/{num_frames} (idx={idx}): No face detected ✗")
    
    cap.release()
    
    print(f"  Total frames with detected faces: {frames_with_face}/{num_frames}")
    
    faces_array = np.stack(faces, axis=0)
    faces_tensor = torch.from_numpy(faces_array).float().permute(3, 0, 1, 2) / 127.5 - 1.0
    faces_tensor = faces_tensor.unsqueeze(0)
    
    return faces_tensor


def jumble_frames(video_tensor):
    """
    Jumble/shuffle the frames in a video tensor to create temporal inconsistency.
    
    Args:
        video_tensor: (B, C, F, H, W) tensor
        
    Returns:
        Jumbled video tensor with same shape
    """
    B, C, F, H, W = video_tensor.shape
    
    # Generate random permutation of frame indices
    perm = torch.randperm(F)
    
    print(f"  Original frame order: {list(range(F))}")
    print(f"  Jumbled frame order:  {perm.tolist()}")
    
    # Shuffle frames along the frame dimension
    jumbled = video_tensor[:, :, perm, :, :]
    
    return jumbled


def main():
    parser = argparse.ArgumentParser(description="Extract faces from video and calculate TREPA loss")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--num_frames", type=int, default=16, help="Number of frames to extract")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pipnet_path", type=str, default=None, help="Path to PIPNet weights")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TREPA Loss Demo - Temporal Consistency Test")
    print("=" * 60)
    print(f"Device: {args.device}")
    print()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    # Initialize face extractor
    print("Initializing face extractor...")
    face_extractor = FaceExtractor(device=args.device, pipnet_path=args.pipnet_path)
    face_extractor.setup()
    
    # Extract faces from video (ORIGINAL)
    print(f"\nProcessing video: {args.video}")
    print("-" * 40)
    original_tensor = extract_faces_from_video(
        args.video, 
        face_extractor,
        num_frames=args.num_frames
    )
    print(f"  Original tensor shape: {original_tensor.shape}")
    
    # Create FAKE by jumbling frames
    print("\n" + "-" * 40)
    print("Creating FAKE video by jumbling frames...")
    fake_tensor = jumble_frames(original_tensor)
    print(f"  Fake tensor shape: {fake_tensor.shape}")
    
    # Initialize TREPA Loss
    print("\n" + "=" * 60)
    print("TREPA Loss Calculation")
    print("=" * 60)
    
    print("\nInitializing TREPA Loss (VideoMAE v2)...")
    trepa = TREPALoss(device=args.device)
    
    print(f"\nComputing TREPA loss between original and jumbled frames...")
    loss = trepa(fake_tensor, original_tensor)
    loss_value = loss.item()
    
    # Also compute self-comparison for reference
    print("Computing self-comparison (original vs original)...")
    self_loss = trepa(original_tensor, original_tensor)
    self_loss_value = self_loss.item()
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Self-comparison loss (original vs original): {self_loss_value:.6f}")
    print(f"Jumbled comparison loss (jumbled vs original): {loss_value:.6f}")
    print(f"Difference: {loss_value - self_loss_value:.6f}")
    
    print("\nInterpretation:")
    print("  → Self-comparison should be ~0 (identical temporal dynamics)")
    print("  → Jumbled comparison should be higher (temporal inconsistency detected)")
    
    if loss_value > self_loss_value + 0.001:
        print("\n  ✓ TREPA successfully detects temporal inconsistency from frame jumbling!")
    else:
        print("\n  ! Unexpected: Jumbled frames have similar loss to original")
    
    print()


if __name__ == "__main__":
    main()
