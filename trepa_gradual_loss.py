import cv2
import numpy as np
import torch
import argparse
import os
import sys

# Add current directory to path to allow importing from simple_trepa_demo
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from simple_trepa_demo import FaceExtractor, TREPALoss
except ImportError:
    # If running from a different directory, try to find the file
    print("Could not import from simple_trepa_demo. Make sure it is in the same directory.")
    sys.exit(1)


def extract_faces_at_indices(video_path, face_extractor, frame_indices, target_size=224):
    """
    Extract faces from specific video frame indices and return as tensor.
    
    Args:
        video_path: Path to the video file
        face_extractor: Instance of FaceExtractor
        frame_indices: List or array of frame indices to extract
        target_size: Size to resize face crops to
        
    Returns:
        (1, C, F, H, W) tensor containing the extracted faces
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    faces = []
    
    # Optimize reading: sort indices to read sequentially where possible
    # But we need to maintain the output order as requested in frame_indices
    # So we'll read into a map {index: face} then reconstruct
    needed_indices = set(frame_indices)
    extracted_faces = {}
    
    max_index = max(frame_indices)
    if max_index >= total_frames:
        print(f"Warning: Max requested index {max_index} exceeds video length {total_frames}. Clamping indices.")
        frame_indices = [min(idx, total_frames - 1) for idx in frame_indices]
        needed_indices = set(frame_indices)
    
    # Iterate through the video once to get all needed frames
    # This is more efficient than seeking back and forth if indices are scattered but generally forward
    current_frame_pos = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    sorted_needed = sorted(list(needed_indices))
    
    for req_idx in sorted_needed:
        # Seek if we are far behind
        if req_idx > current_frame_pos + 10: # arbitrary threshold for seeking vs reading
            cap.set(cv2.CAP_PROP_POS_FRAMES, req_idx)
            current_frame_pos = req_idx
            
        # Read forward until we hit the frame (usually just 0 or a few frames if close)
        while current_frame_pos <= req_idx:
            ret, frame = cap.read()
            if not ret:
                break
            
            if current_frame_pos == req_idx:
                face, _ = face_extractor.detect_face(frame)
                if face is not None and face.size > 0:
                    face_resized = cv2.resize(face, (target_size, target_size))
                    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                    extracted_faces[req_idx] = face_rgb
                else:
                    # Black frame if no face
                    extracted_faces[req_idx] = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            
            current_frame_pos += 1
            
    cap.release()
    
    # Reconstruct the list in the requested order
    final_faces_list = []
    for idx in frame_indices:
        if idx in extracted_faces:
            final_faces_list.append(extracted_faces[idx])
        else:
             # Fallback for missing frames (e.g. read error)
            final_faces_list.append(np.zeros((target_size, target_size, 3), dtype=np.uint8))

    faces_array = np.stack(final_faces_list, axis=0)
    # Convert to standard format: (1, C, F, H, W), normalized [-1, 1]
    faces_tensor = torch.from_numpy(faces_array).float().permute(3, 0, 1, 2) / 127.5 - 1.0
    faces_tensor = faces_tensor.unsqueeze(0)
    
    return faces_tensor


def main():
    parser = argparse.ArgumentParser(description="TREPA Gradual Loss Demo")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pipnet_path", type=str, default=None, help="Path to PIPNet weights")
    parser.add_argument("--max_stride", type=int, default=10, help="Maximum stride to test")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TREPA Gradual Loss Demo")
    print("=" * 60)
    print(f"Video: {args.video}")
    print(f"Device: {args.device}")
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return

    # Initialize components
    print("\nInitializing FaceExtractor...")
    face_extractor = FaceExtractor(device=args.device, pipnet_path=args.pipnet_path)
    face_extractor.setup()
    
    print("Initializing TREPA Loss...")
    trepa = TREPALoss(device=args.device)
    
    # 1. Extract Original Frames (0, 1, 2, ... 15)
    print("\nExtracting ORIGINAL sequence (frames 0-15)...")
    original_indices = list(range(16))
    original_tensor = extract_faces_at_indices(args.video, face_extractor, original_indices)
    original_tensor = original_tensor.to(args.device)
    print("  Original tensor ready.")

    # 2. Iterate through strides
    print("\n" + "=" * 60)
    print(f"Testing strides 1 to {args.max_stride}")
    print("=" * 60)
    print(f"{'Stride':<10} | {'Indices (first 5 of 16)':<30} | {'TREPA Loss':<15} | {'Diff from Self':<15}")
    print("-" * 80)

    # First calculate self-loss (stride 1 should be identical if we re-extract, 
    # but strictly speaking compared to itself it is 0. 
    # "Stride 1" logic: 0, 1, 2... is the reference.
    
    results = []

    for stride in range(1, args.max_stride + 1):
        # Calculate indices: 0, 1*s, 2*s, ... 15*s
        fake_indices = [i * stride for i in range(16)]
        
        # Helper to show indices string
        indices_str = str(fake_indices[:5]) + "..."
        
        # Optimization: For stride 1, we already have the tensor (original_tensor)
        if stride == 1:
            loss_val = trepa(original_tensor, original_tensor).item()
            print(f"{stride:<10} | {indices_str:<30} | {loss_val:.6f}       | {0.0:.6f}")
            results.append((stride, loss_val))
            continue
            
        # Extract fake sequence
        fake_tensor = extract_faces_at_indices(args.video, face_extractor, fake_indices)
        fake_tensor = fake_tensor.to(args.device)
        
        # Calculate Loss
        loss = trepa(fake_tensor, original_tensor)
        loss_val = loss.item()
        
        # Compare to self-loss (assumed close to 0, but good to track raw value)
        # We compare against the stride-1 loss result
        diff = loss_val - results[0][1] if results else loss_val
        
        print(f"{stride:<10} | {indices_str:<30} | {loss_val:.6f}       | {diff:.6f}")
        results.append((stride, loss_val))

    print("-" * 80)
    print("\nSummary:")
    for stride, loss in results:
        print(f"  Stride {stride}: Loss = {loss:.6f}")

if __name__ == "__main__":
    main()
