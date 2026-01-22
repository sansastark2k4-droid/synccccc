try:
    from moviepy.editor import VideoFileClip, CompositeVideoClip
    from moviepy.video.VideoClip import VideoClip
except ImportError:
    from moviepy.video.io.VideoFileClip import VideoFileClip
    from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
    from moviepy.video.VideoClip import VideoClip

import numpy as np
from scipy.ndimage import gaussian_filter

def ease_in_out_cubic(t):
    """Smooth easing function for animation"""
    if t < 0.5:
        return 4 * t * t * t
    else:
        return 1 - pow(-2 * t + 2, 3) / 2

class GenieProcessor:
    def __init__(self, fps=25, duration=1.5, blur_amount=50):
        self.fps = fps
        self.duration = duration
        self.blur_amount = blur_amount
        self.total_frames = int(fps * duration)
    
    def process_frame(self, frame, frame_index):
        """
        Applies the roll-up effect to a single numpy frame (H, W, 3).
        
        Args:
            frame: Numpy array (H, W, 3) - BGR or RGB
            frame_index: The current frame number (0-based)
            
        Returns:
            Processed frame with black overlay
        """
        # Calculate time t
        t = frame_index / self.fps
        
        # Optimization: If animation is done, return original frame
        if t >= self.duration:
            return frame
            
        h, w = frame.shape[:2]
        
        # Calculate progress (0.0 to 1.0)
        progress = ease_in_out_cubic(t / self.duration)
        
        # Calculate the Y-coordinate of the reveal line.
        # It moves from H (bottom) to 0 (top).
        # Pixels > reveal_y are visible (revealed).
        # Pixels < reveal_y are black (hidden).
        reveal_y = int(h * (1.0 - progress))
        
        # Create the mask (single channel, float)
        # Initialize as 1.0 (visible) shape (H, 1)
        mask = np.ones((h, 1), dtype=np.float32)
        
        # Apply the hard cut
        if reveal_y > 0:
            mask[:reveal_y, :] = 0.0
            
            # Apply linear gradient blur at the edge
            if self.blur_amount > 0:
                # The gradient spans 'blur_amount' pixels *above* the reveal_y line
                blur_height = self.blur_amount * 2
                start_gradient = max(0, reveal_y - blur_height)
                end_gradient = reveal_y
                
                # Create linear gradient from 0 to 1
                if end_gradient > start_gradient:
                    gradient_len = end_gradient - start_gradient
                    gradient = np.linspace(0, 1, gradient_len).reshape(-1, 1)
                    mask[start_gradient:end_gradient, :] = gradient

        # Reshape mask to (H, 1, 1) to broadcast against (H, W, C)
        # Dimensions alignment:
        # Frame: (H, W, C)
        # Mask:  (H, 1, 1) -> Broadcasts to (H, W, C)
        mask = mask.reshape(h, 1, 1)
        
        # Apply mask: frame * mask
        # Cast to uint8 at the end
        processed_frame = (frame * mask).astype(np.uint8)
        
        return processed_frame

def create_rollup_effect(video_clip, duration=1.5, blur_amount=50):
    """
    Creates a black roll-up reveal effect with blur
    Starts with black covering the video, then reveals from bottom to top
    
    Args:
        video_clip: VideoFileClip object
        duration: Duration of the roll-up effect in seconds
        blur_amount: Amount of blur on mask edge (0 = no blur, higher = more blur)
    
    Returns:
        CompositeVideoClip with roll-up effect applied
    """
    w, h = video_clip.size
    
    def make_frame(t):
        """Generate frame for the roll-up effect"""
        # Create black frame with alpha channel
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Calculate progress with easing
        if t <= duration:
            progress = ease_in_out_cubic(t / duration)
        else:
            progress = 1.0
        
        # Calculate reveal height from bottom
        # At t=0: reveal_height = 0 (all black)
        # At t=duration: reveal_height = h (fully revealed)
        reveal_height = int(h * progress)
        
        # Create alpha mask (1 = black visible, 0 = transparent/video visible)
        alpha = np.ones((h, w), dtype=np.float32)
        
        # Reveal from bottom
        if reveal_height > 0:
            # Make bottom part transparent to reveal video
            reveal_start = h - reveal_height
            alpha[reveal_start:, :] = 0.0
            
            # Apply blur gradient at the edge
            if blur_amount > 0 and reveal_start > 0:
                blur_height = min(int(blur_amount * 2), reveal_start)
                edge_start = max(0, reveal_start - blur_height)
                
                # Create gradient from black to transparent
                for i in range(edge_start, reveal_start):
                    if i >= 0 and i < h:
                        # Distance from edge (0 to 1)
                        distance = (reveal_start - i) / blur_height
                        alpha[i, :] = distance
                
                # Apply Gaussian blur for smooth transition
                alpha = gaussian_filter(alpha, sigma=max(1, blur_amount/20))
        
        # Clamp alpha values between 0 and 1
        alpha = np.clip(alpha, 0, 1)
        
        # Apply alpha to frame
        frame_with_alpha = np.dstack([frame, (alpha * 255).astype(np.uint8)])
        
        return frame_with_alpha
    
    # Create the roll-up clip
    rollup_clip = VideoClip(make_frame, duration=video_clip.duration)
    rollup_clip = rollup_clip.with_fps(video_clip.fps)
    
    # Composite the roll-up over the video
    final_clip = CompositeVideoClip([video_clip, rollup_clip])
    
    return final_clip

def apply_genie_animation(input_video_path, output_video_path, duration=1.5):
    input_video = VideoFileClip(input_video_path)
    video_with_effect = create_rollup_effect(input_video, duration=duration, blur_amount=50)
    video_with_effect.write_videofile(output_video_path, codec='libx264', audio_codec='aac')
    input_video.close()
    video_with_effect.close()

if __name__ == "__main__":
    # Hard-coded values
    VIDEO1_PATH = "/workspace/DINet/DINet/asserts/inference_result/1_facial_dubbing_Intro_paused.mp4"
    VIDEO2_PATH = "/workspace/flamai-lipsync-dinet/lipsync/inference_data/videos/karishma_speaking_segment_003_mask.mp4"
    OUTPUT1_PATH = "video1_rollup.mp4"
    OUTPUT2_PATH = "video2_rollup.mp4"
    EFFECT_DURATION = 2.0  # Duration of roll-up effect in seconds
    BLUR_AMOUNT = 50  # Amount of blur on mask edge (0-100, higher = more blur)

    # Process first video
    print("Processing first video...")
    video1 = VideoFileClip(VIDEO1_PATH)
    video1_with_effect = create_rollup_effect(video1, EFFECT_DURATION, BLUR_AMOUNT)
    video1_with_effect.write_videofile(OUTPUT1_PATH, codec='libx264', audio_codec='aac')
    video1.close()
    video1_with_effect.close()
    print(f"First video saved to {OUTPUT1_PATH}")

    # Process second video
    print("\nProcessing second video...")
    video2 = VideoFileClip(VIDEO2_PATH)
    video2_with_effect = create_rollup_effect(video2, EFFECT_DURATION, BLUR_AMOUNT)
    video2_with_effect.write_videofile(OUTPUT2_PATH, codec='libx264', audio_codec='aac')
    video2.close()
    video2_with_effect.close()
    print(f"Second video saved to {OUTPUT2_PATH}")

    print("\nAll videos processed successfully!")