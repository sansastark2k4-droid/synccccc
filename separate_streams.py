import os
import glob
import sys

PROJECT_ID = "gen_test_000"
INPUT_DIR = f"./asserts/{PROJECT_ID}_inference_result/video_frames/answer_1"

# Video: 1920 (H) * 1080 (W) * 3 (RGB)
#VIDEO_BYTES_PER_FRAME = 1920 * 1080 * 3  # 6,220,800 bytes
VIDEO_BYTES_PER_FRAME = 1080 * 1920 * 3  # 6,220,800 bytes
# Audio: 640 samples * 2 bytes/sample (int16)
AUDIO_BYTES_PER_CHUNK = 640 * 2             # 1,280 bytes

TOTAL_CHUNK_SIZE = VIDEO_BYTES_PER_FRAME + AUDIO_BYTES_PER_CHUNK

# --- 2. Define Output Files ---
OUTPUT_VIDEO_FILE = "video.raw"
OUTPUT_AUDIO_FILE = "audio.pcm"

print(f"Reading from: {INPUT_DIR}")
print(f"Writing video to: {OUTPUT_VIDEO_FILE}")
print(f"Writing audio to: {OUTPUT_AUDIO_FILE}")

# --- 3. Find and Sort Input Files ---
# We must sort the files to ensure they are in the correct order (e.g., 00001, 00002, ...)
try:
    file_pattern = os.path.join(INPUT_DIR, '*.bin')
    file_list = sorted(glob.glob(file_pattern))
    
    if not file_list:
        print(f"Error: No '.bin' files found in '{INPUT_DIR}'")
        sys.exit(1)
        
    print(f"Found {len(file_list)} files to process.")

except Exception as e:
    print(f"Error finding files: {e}")
    sys.exit(1)

# --- 4. Open Output Files and Process ---
try:
    with open(OUTPUT_VIDEO_FILE, 'wb') as f_vid_out, \
         open(OUTPUT_AUDIO_FILE, 'wb') as f_aud_out:
        
        for i, filepath in enumerate(file_list):
            try:
                # Read the combined file
                with open(filepath, 'rb') as f_in:
                    # Read the first N bytes as video
                    video_data = f_in.read(VIDEO_BYTES_PER_FRAME)
                    
                    # Read the next M bytes as audio
                    audio_data = f_in.read(AUDIO_BYTES_PER_CHUNK)
                    
                    # Check that we got the right amount of data
                    if len(video_data) != VIDEO_BYTES_PER_FRAME or \
                       len(audio_data) != AUDIO_BYTES_PER_CHUNK:
                       
                        print(f"Warning: Skipping malformed file {filepath}")
                        continue
                    
                    # Write to the continuous raw files
                    f_vid_out.write(video_data)
                    f_aud_out.write(audio_data)

            except Exception as e:
                print(f"Error processing file {filepath}: {e}")

            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} / {len(file_list)} files...")

    print("\nFile splitting complete.")
    print(f"Created '{OUTPUT_VIDEO_FILE}' ({os.path.getsize(OUTPUT_VIDEO_FILE)} bytes)")
    print(f"Created '{OUTPUT_AUDIO_FILE}' ({os.path.getsize(OUTPUT_AUDIO_FILE)} bytes)")

except Exception as e:
    print(f"Error writing output files: {e}")

##################################
"""
ffmpeg -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i video.raw -f s16le -ar 16000 -ac 1 -i audio.pcm -c:v libx264 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 128k combine_test.mp4
ffmpeg -y -f rawvideo -pix_fmt bgr24 -s 1080x1920 -r 25 -i video.raw -f s16le -ar 16000 -ac 1 -i audio.pcm -c:v libx264 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 128k combine_test.mp4
"""
##################################