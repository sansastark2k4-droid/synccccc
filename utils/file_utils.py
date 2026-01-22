import os
import subprocess
import shutil
import json

import math

import pandas as pd

def get_video_duration(video_path: str) -> float:
    """
    Get the duration of a video file using ffprobe.
    
    Args:
        video_path (str): Path to the video file
        
    Returns:
        float: Duration in seconds
        
    Raises:
        RuntimeError: If ffprobe fails or video duration cannot be determined
    """
    try:
        command = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            video_path
        ]
        
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        probe_data = json.loads(result.stdout)
        duration = float(probe_data['format']['duration'])
        return duration
        
    except (subprocess.CalledProcessError, KeyError, ValueError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Could not determine video duration for '{video_path}': {e}")

def split_video(
    video_path: str,
    segment_duration: int,
    output_dir: str = None,
    min_segment_duration: float = 20,
    exact_split: bool = True
) -> str:
    """
    Splits a video into fixed-length segments using ffmpeg.
    
    Special case: If the entire video is shorter than min_segment_duration,
    it will be copied as-is without splitting (creating a single segment).

    Args:
        video_path (str): The absolute path to the input video file.
        segment_duration (int): The duration of each segment in seconds.
        output_dir (str, optional): The directory to save the segments in. 
                                    If None, a new directory is created in the
                                    same location as the video. Defaults to None.
        min_segment_duration (float, optional): Minimum duration for segments to keep.
                                              Segments shorter than this will be deleted.
                                              Defaults to 20 (keep segments >= 20s).
        exact_split (bool, optional): If True, re-encodes to force exact segment durations.
                                     If False, uses stream copy (faster but imprecise cuts at keyframes).
                                     Defaults to True.

    Returns:
        str: The path to the directory containing the video segments.
        
    Raises:
        FileNotFoundError: If the input video_path does not exist.
        RuntimeError: If ffmpeg/ffprobe is not installed or if there's an ffmpeg error.
    """
    # 1. Validate that ffmpeg and ffprobe are installed
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg is not installed or not found in your system's PATH. "
            "Please install ffmpeg to use this function."
        )
    
    if not shutil.which("ffprobe"):
        raise RuntimeError(
            "ffprobe is not installed or not found in your system's PATH. "
            "Please install ffmpeg (which includes ffprobe) to use this function."
        )

    # 2. Validate input video path
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"No file found at '{video_path}'")

    # 3. Set up the output directory
    if output_dir is None:
        video_dir = os.path.dirname(video_path)
        video_filename = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(video_dir, f"{video_filename}_segments")
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Segments will be saved in: {output_dir}")

    # 4. Check video duration before splitting
    try:
        video_duration = get_video_duration(video_path)
        print(f"📹 Video duration: {video_duration:.2f} seconds")
        
        # Special case: if video is shorter than min_segment_duration, just copy it
        if min_segment_duration > 0 and video_duration < min_segment_duration:
            print(f"⚠️  Video duration ({video_duration:.2f}s) is less than minimum segment duration ({min_segment_duration}s)")
            print(f"📋 Copying entire video as single segment...")
            
            output_path = os.path.join(output_dir, "0.mp4")
            shutil.copy2(video_path, output_path)
            
            print(f"✅ Single segment created: {output_path}")
            return output_dir
            
    except RuntimeError as e:
        print(f"⚠️  Warning: Could not determine video duration: {e}")
        print(f"   Proceeding with normal split operation...")

    # 5. Construct and execute the ffmpeg command
    output_pattern = os.path.join(output_dir, "%d.mp4")
    
    if exact_split:
        print(f"🎯 Using EXACT split mode (re-encoding with forced keyframes)")
        # For exact splits, we need to re-encode with forced keyframes
        command = [
            'ffmpeg',
            '-i', video_path,
            '-force_key_frames', f'expr:gte(t,n_forced*{segment_duration})',  # Force keyframe every segment_duration seconds
            '-c:v', 'libx264',           # Re-encode video with H.264
            '-preset', 'medium',          # Balance between speed and quality
            '-crf', '23',                 # Quality level (lower = better quality, 23 is default)
            '-c:a', 'aac',                # Re-encode audio with AAC
            '-b:a', '128k',               # Audio bitrate
            '-map', '0',
            '-segment_time', str(segment_duration),
            '-f', 'segment',
            '-reset_timestamps', '1',
            output_pattern
        ]
    else:
        print(f"⚡ Using FAST split mode (stream copy, cuts at keyframes only)")
        # Fast mode: stream copy without re-encoding (cuts only at keyframes)
        command = [
            'ffmpeg',
            '-i', video_path,
            '-c', 'copy',
            '-map', '0',
            '-segment_time', str(segment_duration),
            '-f', 'segment',
            '-reset_timestamps', '1',
            output_pattern
        ]

    print(f"\n🚀 Running ffmpeg command...\n{' '.join(command)}\n")

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True
        )
        print("✅ Video split successfully!")
        print("\n--- FFMPEG Output ---")
        print(result.stderr)
        print("---------------------\n")
        
    except subprocess.CalledProcessError as e:
        print("❌ Error occurred during ffmpeg execution.")
        error_message = (
            f"FFMPEG Error (Exit Code: {e.returncode}):\n"
            f"{e.stderr}"
        )
        raise RuntimeError(error_message) from e

    # 6. Filter segments based on minimum duration (if specified)
    if min_segment_duration > 0:
        print(f"\n🔍 Filtering segments with minimum duration of {min_segment_duration} seconds...")
        
        segment_files = []
        for filename in os.listdir(output_dir):
            if filename.endswith('.mp4') and filename[:-4].isdigit():
                segment_files.append(filename)
        
        segment_files.sort(key=lambda x: int(x[:-4]))
        
        segments_removed = 0
        segments_kept = 0
        
        for segment_file in segment_files:
            segment_path = os.path.join(output_dir, segment_file)
            
            try:
                duration = get_video_duration(segment_path)
                
                if duration < min_segment_duration:
                    print(f"  🗑️  Removing {segment_file} (duration: {duration:.2f}s)")
                    os.remove(segment_path)
                    segments_removed += 1
                else:
                    print(f"  ✅ Keeping {segment_file} (duration: {duration:.2f}s)")
                    segments_kept += 1
                    
            except RuntimeError as e:
                print(f"  ⚠️  Warning: Could not check duration for {segment_file}: {e}")
                print(f"     Keeping segment by default.")
                segments_kept += 1
        
        print(f"\n📊 Filtering complete:")
        print(f"   • Segments kept: {segments_kept}")
        print(f"   • Segments removed: {segments_removed}")
        
        if segments_kept == 0:
            print("⚠️  Warning: No segments remain after filtering!")
            print("💡 Tip: Consider using a smaller min_segment_duration value")

    return output_dir

def split_landmarks_csv(
    source_csv_path: str,
    segments_dir: str,
    segment_duration: int,
    fps: float,
    output_csv_dir: str
) -> str:
    """
    Splits a landmarks CSV file into segments corresponding to video segments.
    
    Each segment CSV will contain the facial landmark data for frames within that
    segment's time range. Frame numbers are reset to start from 1 for each segment.
    
    Args:
        source_csv_path (str): Path to the source landmarks CSV file
        segments_dir (str): Directory where video segments are stored (returned as-is)
        segment_duration (int): Duration of each segment in seconds
        fps (float): Frames per second of the video
        output_csv_dir (str): Directory to save the segmented CSV files
        
    Returns:
        str: The path to the video segments directory (segments_dir)
        
    Raises:
        FileNotFoundError: If the source CSV file does not exist
        ValueError: If the CSV is empty or malformed
    """    
    # Validate input CSV path
    if not os.path.isfile(source_csv_path):
        raise FileNotFoundError(f"No file found at '{source_csv_path}'")
    
    # Create output directory
    os.makedirs(output_csv_dir, exist_ok=True)
    print(f"✅ Landmark CSVs will be saved in: {output_csv_dir}")
    
    # Read the CSV
    try:
        df = pd.read_csv(source_csv_path)
    except Exception as e:
        raise ValueError(f"Could not read CSV file: {e}")
    
    if df.empty:
        raise ValueError("CSV file is empty")
    
    if 'frame' not in df.columns:
        raise ValueError("CSV file must contain a 'frame' column")
    
    # Get the last frame number
    last_frame = df['frame'].max()
    print(f"📊 Total frames in CSV: {last_frame}")
    
    # Calculate total video duration and number of segments
    total_duration = last_frame / fps
    print(f"🎬 Total video duration: {total_duration:.2f} seconds (at {fps} fps)")
    
    # Special case: if video is shorter than segment_duration, create single segment
    if total_duration < segment_duration:
        print(f"⚠️  Video duration ({total_duration:.2f}s) is less than segment duration ({segment_duration}s)")
        print(f"📋 Creating single segment CSV...")
        
        # Reset frame numbers to start from 1
        df_segment = df.copy()
        df_segment['frame'] = range(1, len(df_segment) + 1)
        
        output_path = os.path.join(output_csv_dir, "0.csv")
        df_segment.to_csv(output_path, index=False)
        print(f"✅ Single segment CSV created: {output_path} with {len(df_segment)} frames")
        
        return segments_dir
    
    # Calculate number of segments
    frames_per_segment = segment_duration * fps
    num_segments = math.ceil(last_frame / frames_per_segment)
    print(f"📦 Creating {num_segments} segment CSVs...")
    
    # Create each segment CSV
    for segment_idx in range(num_segments):
        # Calculate frame range for this segment
        # Segment 0: frames 1 to (segment_duration * fps)
        # Segment 1: frames (segment_duration * fps + 1) to (2 * segment_duration * fps)
        # etc.
        start_frame = segment_idx * frames_per_segment + 1
        end_frame = (segment_idx + 1) * frames_per_segment
        
        # Extract rows for this segment
        df_segment = df[(df['frame'] >= start_frame) & (df['frame'] <= end_frame)].copy()
        
        if not df_segment.empty:
            # Reset frame numbers to start from 1
            df_segment['frame'] = range(1, len(df_segment) + 1)
            
            # Save segment CSV
            output_path = os.path.join(output_csv_dir, f"{segment_idx}.csv")
            df_segment.to_csv(output_path, index=False)
            print(f"  ✅ Created {segment_idx}.csv with {len(df_segment)} frames (original frames {start_frame}-{min(end_frame, last_frame)})")
        else:
            print(f"  ⚠️  Segment {segment_idx}.csv would be empty, skipping")
    
    print(f"\n🎉 Successfully created landmark CSV files in '{output_csv_dir}'")
    
    return segments_dir


def split_video_and_landmarks(
    video_path: str,
    csv_path: str,
    segment_duration: int,
    fps: float,
    video_output_dir: str = None,
    csv_output_dir: str = None,
    min_segment_duration: float = 20,
    exact_split: bool = True
) -> tuple[str, str]:
    """
    Master method to split both video and corresponding landmarks CSV into segments.
    Only creates CSV files for video segments that are kept after filtering.
    
    Args:
        video_path (str): Path to the source video file
        csv_path (str): Path to the source landmarks CSV file
        segment_duration (int): Duration of each segment in seconds
        fps (float): Frames per second of the video
        video_output_dir (str, optional): Directory to save video segments. 
                                         If None, created next to video file.
        csv_output_dir (str, optional): Directory to save CSV segments.
                                       If None, created next to CSV file.
        min_segment_duration (float, optional): Minimum duration for segments to keep.
                                              Defaults to 20 seconds.
        exact_split (bool, optional): If True, re-encodes video for exact segment durations.
                                     If False, uses stream copy (faster but cuts at keyframes).
                                     Defaults to True.
    
    Returns:
        tuple[str, str]: Paths to (video_segments_dir, csv_segments_dir)
    """
    
    print("=" * 80)
    print("SPLITTING VIDEO AND LANDMARKS")
    print("=" * 80)
    
    # Step 1: Split the video
    print("\n📹 STEP 1: Splitting video...")
    print("-" * 80)
    video_segments_dir = split_video(
        video_path=video_path,
        segment_duration=segment_duration,
        output_dir=video_output_dir,
        min_segment_duration=min_segment_duration,
        exact_split=exact_split
    )
    
    # Step 2: Determine which video segments exist
    print("\n🔍 STEP 2: Checking which video segments were kept...")
    print("-" * 80)
    
    segment_files = []
    for filename in os.listdir(video_segments_dir):
        if filename.endswith('.mp4') and filename[:-4].isdigit():
            segment_files.append(filename)
    
    # Sort by segment number
    segment_files.sort(key=lambda x: int(x[:-4]))
    
    if not segment_files:
        raise RuntimeError("No video segments were created or kept!")
    
    print(f"Found {len(segment_files)} video segment(s): {', '.join(segment_files)}")
    
    # Get segment indices and their actual durations
    segment_info = []
    for segment_file in segment_files:
        segment_idx = int(segment_file[:-4])
        segment_path = os.path.join(video_segments_dir, segment_file)
        
        try:
            duration = get_video_duration(segment_path)
            segment_info.append((segment_idx, duration))
            print(f"  • Segment {segment_idx}: {duration:.2f}s")
        except RuntimeError as e:
            print(f"  ⚠️  Warning: Could not get duration for segment {segment_idx}: {e}")
            # Assume standard segment duration
            segment_info.append((segment_idx, segment_duration))
    
    # Step 3: Split the landmarks CSV
    print("\n📊 STEP 3: Splitting landmarks CSV...")
    print("-" * 80)
    
    # Validate CSV path
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"No file found at '{csv_path}'")
    
    # Set up CSV output directory
    if csv_output_dir is None:
        csv_dir = os.path.dirname(csv_path)
        csv_filename = os.path.splitext(os.path.basename(csv_path))[0]
        csv_output_dir = os.path.join(csv_dir, f"{csv_filename}_segments")
    
    os.makedirs(csv_output_dir, exist_ok=True)
    print(f"✅ Landmark CSVs will be saved in: {csv_output_dir}")
    
    # Read the CSV
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Could not read CSV file: {e}")
    
    if df.empty:
        raise ValueError("CSV file is empty")
    
    if 'frame' not in df.columns:
        raise ValueError("CSV file must contain a 'frame' column")
    
    last_frame = df['frame'].max()
    print(f"📊 Total frames in CSV: {last_frame}")
    
    # Create CSV for each existing video segment
    frames_per_segment = segment_duration * fps
    
    for segment_idx, actual_duration in segment_info:
        # Calculate frame range for this segment based on its index
        start_frame = int(segment_idx * frames_per_segment + 1)
        
        # Use actual duration to determine end frame if available
        # This handles cases where segments might be slightly different from expected
        expected_end_frame = int((segment_idx + 1) * frames_per_segment)
        actual_frames_in_segment = int(actual_duration * fps)
        end_frame = min(start_frame + actual_frames_in_segment - 1, expected_end_frame, last_frame)
        
        # Extract rows for this segment
        df_segment = df[(df['frame'] >= start_frame) & (df['frame'] <= end_frame)].copy()
        
        if not df_segment.empty:
            # Reset frame numbers to start from 1
            df_segment['frame'] = range(1, len(df_segment) + 1)
            
            # Save segment CSV
            output_path = os.path.join(csv_output_dir, f"{segment_idx}.csv")
            df_segment.to_csv(output_path, index=False)
            print(f"  ✅ Created {segment_idx}.csv with {len(df_segment)} frames (original frames {start_frame}-{end_frame})")
        else:
            print(f"  ⚠️  No frames found for segment {segment_idx} in range {start_frame}-{end_frame}")
    
    print("\n" + "=" * 80)
    print("✅ COMPLETE!")
    print(f"   Video segments: {video_segments_dir}")
    print(f"   CSV segments:   {csv_output_dir}")
    print("=" * 80 + "\n")
    
    return video_segments_dir, csv_output_dir


# --- Example Usage ---
if __name__ == "__main__":
    # NOTE: Before running, create a dummy video file or use your own.
    # You can create a 1-minute dummy video with this ffmpeg command:
    # ffmpeg -f lavfi -i testsrc=duration=60:size=1280x720:rate=30 -pix_fmt yuv420p -y input.mp4
    
    try:
        # Define the path to your video and the desired segment length
        input_video_file = "input.mp4"  # IMPORTANT: Change this to your video file's path
        segment_length_in_seconds = 10
        minimum_segment_duration = 5   # NEW: Only keep segments longer than 5 seconds
        
        # Call the function to split the video with filtering
        segments_folder = split_video(
            video_path=input_video_file, 
            segment_duration=segment_length_in_seconds,
            min_segment_duration=minimum_segment_duration
        )
        
        print(f"\n🎉 Success! Filtered segments are located in the folder: '{segments_folder}'")
        
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\nAn error occurred: {e}")