import glob
import os
import cv2
import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import List, Tuple, Dict, Optional
import queue
from functools import partial
import psutil

from dinet_utils.data_processing import load_landmark_openface, compute_crop_radius

def crop_face_according_openfaceLM_parallel(openface_landmark_dir, video_frame_dir, 
                                          res_crop_face_dir, clip_length,
                                          max_video_workers=4, max_clip_workers=2, 
                                          max_frame_workers=4, progress_callback=None):
    """Parallelized version of crop_face_according_openfaceLM with multi-level concurrency.

    Args:
        openface_landmark_dir: Directory containing .csv landmark files
        video_frame_dir: Directory containing extracted video frames
        res_crop_face_dir: Output directory for cropped faces
        clip_length: Length of video clips
        max_video_workers: Max parallel videos to process
        max_clip_workers: Max parallel clips per video
        max_frame_workers: Max parallel frames per clip
        progress_callback: Optional callback for progress updates
    """
    print("Starting parallelized face cropping...")
    start_time = time.time()

    '''
    print("==============================")
    current = os.getcwd()
    parent = os.path.dirname(current)
    print(current)
    print(parent)
    print(openface_landmark_dir)
    print("==============================")
    '''

    # Validate input directories
    if not os.path.exists(openface_landmark_dir):
        raise ValueError(f"OpenFace landmark directory not found: {openface_landmark_dir}")
    if not os.path.exists(video_frame_dir):
        raise ValueError(f"Video frame directory not found: {video_frame_dir}")
    
    # Create output directory
    os.makedirs(res_crop_face_dir, exist_ok=True)
    
    # Get all landmark files
    landmark_openface_path_list = glob.glob(os.path.join(openface_landmark_dir, '*.csv'))
    
    if not landmark_openface_path_list:
        print("No landmark files found!")
        return
    
    print(f"Found {len(landmark_openface_path_list)} videos to process")
    
    # Progress tracking
    total_videos = len(landmark_openface_path_list)
    processed_videos = 0
    failed_videos = 0
    total_clips_processed = 0
    
    def update_progress(current, total, message=""):
        if progress_callback:
            progress_callback(current, total, message)
        else:
            print(f"Progress: {current}/{total} videos - {message}")
    
    # Process videos in parallel
    with ThreadPoolExecutor(max_workers=max_video_workers) as video_executor:
        # Submit all video processing jobs
        future_to_video = {
            video_executor.submit(
                process_single_video_parallel,
                landmark_path,
                video_frame_dir,
                res_crop_face_dir,
                clip_length,
                max_clip_workers,
                max_frame_workers
            ): os.path.basename(landmark_path).replace('.csv', '')
            for landmark_path in landmark_openface_path_list
        }
        
        # Process completed videos
        for future in as_completed(future_to_video):
            video_name = future_to_video[future]
            try:
                clips_processed = future.result()
                processed_videos += 1
                total_clips_processed += clips_processed
                
                update_progress(processed_videos, total_videos, 
                              f"Completed {video_name} ({clips_processed} clips)")
                
            except Exception as e:
                failed_videos += 1
                processed_videos += 1
                print(f"✗ Failed to process video {video_name}: {e}")
                
                update_progress(processed_videos, total_videos, 
                              f"Failed {video_name}")
    
    # Final summary
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("FACE CROPPING SUMMARY")
    print("="*60)
    print(f"Total processing time:    {total_time:.2f}s")
    print(f"Videos processed:         {processed_videos - failed_videos}")
    print(f"Videos failed:            {failed_videos}")
    print(f"Total clips processed:    {total_clips_processed}")
    print(f"Average time per video:   {total_time/total_videos:.2f}s")
    if total_clips_processed > 0:
        print(f"Average time per clip:    {total_time/total_clips_processed:.3f}s")
    print(f"Processing rate:          {(processed_videos-failed_videos)/total_time:.2f} videos/sec")
    print("="*60)


def process_single_video_parallel(landmark_openface_path, video_frame_dir, res_crop_face_dir, 
                                 clip_length, max_clip_workers=2, max_frame_workers=4):
    """
    Process a single video with parallel clip processing.
    
    Args:
        landmark_openface_path: Path to the landmark CSV file
        video_frame_dir: Directory containing video frames
        res_crop_face_dir: Output directory for cropped faces
        clip_length: Length of video clips
        max_clip_workers: Max parallel clips to process
        max_frame_workers: Max parallel frames per clip
        
    Returns:
        Number of clips processed
    """
    video_name = os.path.basename(landmark_openface_path).replace('.csv', '')
    crop_face_video_dir = os.path.join(res_crop_face_dir, video_name)
    
    # Check if video already processed
    if os.path.exists(crop_face_video_dir) and len(os.listdir(crop_face_video_dir)) > 0:
        existing_clips = len([d for d in os.listdir(crop_face_video_dir) 
                            if os.path.isdir(os.path.join(crop_face_video_dir, d))])
        print(f"Video {video_name} already has {existing_clips} clips processed, skipping...")
        return existing_clips
    
    os.makedirs(crop_face_video_dir, exist_ok=True)
    
    print(f'Cropping face from video: {video_name}...')
    
    try:
        # Load landmark data
        landmark_openface_data = load_landmark_openface(landmark_openface_path).astype(np.int_)
        
        # Check frame directory
        frame_dir = os.path.join(video_frame_dir, video_name)
        if not os.path.exists(frame_dir):
            raise ValueError(f"Frame directory not found: {frame_dir}")
        
        # Get frame count and validate
        frame_files = glob.glob(os.path.join(frame_dir, '*.jpg'))
        if len(frame_files) != landmark_openface_data.shape[0]:
            print(f"Warning: Frame count ({len(frame_files)}) != landmark count ({landmark_openface_data.shape[0]}) for {video_name}")
        
        frame_length = min(len(frame_files), landmark_openface_data.shape[0])
        
        # Calculate clip indices
        end_frame_indices = list(range(clip_length, frame_length, clip_length))
        video_clip_num = len(end_frame_indices)
        
        if video_clip_num == 0:
            print(f"No clips to process for {video_name} (frame_length: {frame_length}, clip_length: {clip_length})")
            return 0
        
        print(f'Processing {video_clip_num} clips for video: {video_name}')
        
        # Get video dimensions from first frame
        first_image = cv2.imread(os.path.join(frame_dir, '000000.jpg'))
        if first_image is None:
            raise ValueError(f"Could not read first frame for {video_name}")
        
        video_h, video_w = first_image.shape[0], first_image.shape[1]
        
        # Process clips in parallel
        clips_processed = 0
        
        with ThreadPoolExecutor(max_workers=max_clip_workers) as clip_executor:
            # Submit clip processing jobs
            future_to_clip = {
                clip_executor.submit(
                    process_single_clip_parallel,
                    i, end_frame_indices[i], clip_length,
                    landmark_openface_data, frame_dir, crop_face_video_dir,
                    (video_w, video_h), video_name, max_frame_workers
                ): i
                for i in range(video_clip_num)
            }
            
            # Process completed clips
            for future in as_completed(future_to_clip):
                clip_idx = future_to_clip[future]
                try:
                    frames_processed = future.result()
                    if frames_processed > 0:
                        clips_processed += 1
                        print(f'✓ Processed clip {clip_idx}/{video_clip_num} for {video_name} ({frames_processed} frames)')
                    else:
                        print(f'✗ Skipped clip {clip_idx}/{video_clip_num} for {video_name}')
                        
                except Exception as e:
                    print(f'✗ Failed to process clip {clip_idx} for {video_name}: {e}')
        
        return clips_processed
        
    except Exception as e:
        print(f"Error processing video {video_name}: {e}")
        return 0


def process_single_clip_parallel(clip_index, end_frame_index, clip_length, 
                               landmark_openface_data, frame_dir, crop_face_video_dir,
                               video_size, video_name, max_frame_workers=4):
    """
    Process a single clip with parallel frame processing.
    
    Args:
        clip_index: Index of the clip
        end_frame_index: End frame index for this clip
        clip_length: Length of the clip
        landmark_openface_data: Landmark data array
        frame_dir: Directory containing video frames
        crop_face_video_dir: Output directory for this video
        video_size: (width, height) of the video
        video_name: Name of the video (for logging)
        max_frame_workers: Max parallel frames to process
        
    Returns:
        Number of frames processed
    """
    start_frame_index = end_frame_index - clip_length
    
    # Create clip output directory
    res_face_clip_dir = os.path.join(crop_face_video_dir, str(clip_index).zfill(6))
    
    # Check if clip already processed
    if os.path.exists(res_face_clip_dir):
        existing_frames = len(glob.glob(os.path.join(res_face_clip_dir, '*.jpg')))
        if existing_frames == clip_length:
            return existing_frames  # Already processed
        else:
            # Partial processing, clean up and reprocess
            import shutil
            shutil.rmtree(res_face_clip_dir)
    
    os.makedirs(res_face_clip_dir, exist_ok=True)
    
    try:
        # Compute crop radius once per clip (uses landmark sequence)
        landmark_sequence = landmark_openface_data[start_frame_index:end_frame_index, :, :]
        crop_flag, radius_clip = compute_crop_radius(video_size, landmark_sequence, random_scale = 1)
        
        if not crop_flag:
            print(f"Skipping clip {clip_index} for {video_name}: invalid crop parameters")
            return 0
        
        radius_clip_1_4 = radius_clip // 4
        
        # Prepare frame processing jobs
        frame_jobs = []
        for frame_index in range(start_frame_index, end_frame_index):
            source_frame_path = os.path.join(frame_dir, str(frame_index).zfill(6) + '.jpg')
            res_crop_face_frame_path = os.path.join(res_face_clip_dir, str(frame_index).zfill(6) + '.jpg')
            
            frame_jobs.append({
                'frame_index': frame_index,
                'source_frame_path': source_frame_path,
                'res_crop_face_frame_path': res_crop_face_frame_path,
                'landmark': landmark_openface_data[frame_index, :, :],
                'radius_clip': radius_clip,
                'radius_clip_1_4': radius_clip_1_4
            })
        
        # Process frames in parallel
        frames_processed = 0
        
        with ThreadPoolExecutor(max_workers=max_frame_workers) as frame_executor:
            # Submit frame processing jobs
            futures = [frame_executor.submit(process_single_frame, job) for job in frame_jobs]
            
            # Wait for completion
            for future in as_completed(futures):
                try:
                    success = future.result()
                    if success:
                        frames_processed += 1
                except Exception as e:
                    print(f"Frame processing error in clip {clip_index}: {e}")
        
        return frames_processed
        
    except Exception as e:
        print(f"Error processing clip {clip_index} for {video_name}: {e}")
        return 0


def process_single_frame(job):
    """
    Process a single frame (crop face and save).
    
    Args:
        job: Dictionary containing frame processing parameters
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Check if output already exists
        if os.path.exists(job['res_crop_face_frame_path']):
            return True
        
        # Load source frame
        source_frame_data = cv2.imread(job['source_frame_path'])
        if source_frame_data is None:
            return False
        
        # Extract cropping parameters
        frame_landmark = job['landmark']
        radius_clip = job['radius_clip']
        radius_clip_1_4 = job['radius_clip_1_4']
        
        # Crop face
        y_start = frame_landmark[29, 1] - radius_clip
        y_end = frame_landmark[29, 1] + radius_clip * 2 + radius_clip_1_4
        x_start = frame_landmark[33, 0] - radius_clip - radius_clip_1_4
        x_end = frame_landmark[33, 0] + radius_clip + radius_clip_1_4
        
        # Validate crop boundaries
        if (y_start < 0 or y_end > source_frame_data.shape[0] or 
            x_start < 0 or x_end > source_frame_data.shape[1]):
            return False
        
        crop_face_data = source_frame_data[y_start:y_end, x_start:x_end, :].copy()
        
        # Save cropped face
        success = cv2.imwrite(job['res_crop_face_frame_path'], crop_face_data)
        return success
        
    except Exception as e:
        print(f"Error processing frame {job['frame_index']}: {e}")
        return False


def crop_face_according_openfaceLM_async(openface_landmark_dir, video_frame_dir, 
                                       res_crop_face_dir, clip_length,
                                       max_video_workers=4, progress_queue=None):
    """
    Asynchronous version for integration into larger pipelines.
    
    Args:
        openface_landmark_dir: Directory containing .csv landmark files
        video_frame_dir: Directory containing extracted video frames  
        res_crop_face_dir: Output directory for cropped faces
        clip_length: Length of video clips
        max_video_workers: Max parallel videos to process
        progress_queue: Queue for progress updates
        
    Returns:
        Dictionary with processing results
    """
    def progress_callback(current, total, message):
        if progress_queue:
            progress_queue.put({
                'current': current,
                'total': total,
                'message': message,
                'stage': 'face_cropping'
            })
    
    start_time = time.time()
    
    # Run the parallel processing
    try:
        crop_face_according_openfaceLM_parallel(
            openface_landmark_dir, video_frame_dir, res_crop_face_dir, clip_length,
            max_video_workers=max_video_workers, max_clip_workers=2, max_frame_workers=4,
            progress_callback=progress_callback
        )
        
        processing_time = time.time() - start_time
        
        # Count results
        video_dirs = [d for d in os.listdir(res_crop_face_dir) 
                     if os.path.isdir(os.path.join(res_crop_face_dir, d))]
        
        total_clips = 0
        for video_dir in video_dirs:
            video_path = os.path.join(res_crop_face_dir, video_dir)
            clips = [d for d in os.listdir(video_path) 
                    if os.path.isdir(os.path.join(video_path, d))]
            total_clips += len(clips)
        
        return {
            'success': True,
            'processing_time': processing_time,
            'videos_processed': len(video_dirs),
            'clips_processed': total_clips,
            'videos_per_sec': len(video_dirs) / processing_time if processing_time > 0 else 0
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'processing_time': time.time() - start_time
        }


# Enhanced version with backward compatibility
def crop_face_according_openfaceLM(openface_landmark_dir, video_frame_dir, res_crop_face_dir, 
                                 clip_length, parallel=True, max_video_workers=None, 
                                 max_clip_workers=2, max_frame_workers=4):
    """
    Enhanced crop_face_according_openfaceLM with optional parallelization.
    
    Args:
        openface_landmark_dir: Directory containing .csv landmark files
        video_frame_dir: Directory containing extracted video frames
        res_crop_face_dir: Output directory for cropped faces
        clip_length: Length of video clips
        parallel: Whether to use parallel processing (default: True)
        max_video_workers: Max parallel videos (auto-detect if None)
        max_clip_workers: Max parallel clips per video
        max_frame_workers: Max parallel frames per clip
    """
    if parallel:
        # Auto-detect optimal worker count if not specified
        if max_video_workers is None:
            cpu_cores = psutil.cpu_count(logical=False)
            max_video_workers = max(1, min(cpu_cores - 1, 4))  # Leave one core, cap at 4
        
        print(f"Using parallel processing: {max_video_workers} video workers, "
              f"{max_clip_workers} clip workers, {max_frame_workers} frame workers")
        
        crop_face_according_openfaceLM_parallel(
            openface_landmark_dir, video_frame_dir, res_crop_face_dir, clip_length,
            max_video_workers, max_clip_workers, max_frame_workers
        )
    else:
        # Use original sequential version
        crop_face_according_openfaceLM_sequential(
            openface_landmark_dir, video_frame_dir, res_crop_face_dir, clip_length
        )


def crop_face_according_openfaceLM_sequential(openface_landmark_dir, video_frame_dir, 
                                            res_crop_face_dir, clip_length):
    """
    Original sequential implementation for backward compatibility.
    """
    print("Using sequential face cropping...")
    
    if not os.path.exists(openface_landmark_dir):
        raise ValueError('Wrong path of openface landmark dir')
    if not os.path.exists(video_frame_dir):
        raise ValueError('Wrong path of video frame dir')
    if not os.path.exists(res_crop_face_dir):
        os.makedirs(res_crop_face_dir, exist_ok=True)
    
    landmark_openface_path_list = glob.glob(os.path.join(openface_landmark_dir, '*.csv'))
    
    for landmark_openface_path in landmark_openface_path_list:
        video_name = os.path.basename(landmark_openface_path).replace('.csv', '')
        crop_face_video_dir = os.path.join(res_crop_face_dir, video_name)
        if not os.path.exists(crop_face_video_dir):
            os.makedirs(crop_face_video_dir)

        print('Cropping face from video: {} ...'.format(video_name))
        landmark_openface_data = load_landmark_openface(landmark_openface_path).astype(np.int_)
        frame_dir = os.path.join(video_frame_dir, video_name)
        
        if not os.path.exists(frame_dir):
            raise ValueError('Run last step to extract video frame')
            
        if len(glob.glob(os.path.join(frame_dir, '*.jpg'))) != landmark_openface_data.shape[0]:
            raise ValueError('Landmark length is different from frame length')
            
        frame_length = min(len(glob.glob(os.path.join(frame_dir, '*.jpg'))), landmark_openface_data.shape[0])
        end_frame_index = list(range(clip_length, frame_length, clip_length))
        video_clip_num = len(end_frame_index)
        
        for i in range(video_clip_num):
            first_image = cv2.imread(os.path.join(frame_dir, '000000.jpg'))
            video_h, video_w = first_image.shape[0], first_image.shape[1]
            crop_flag, radius_clip = compute_crop_radius((video_w, video_h),
                                    landmark_openface_data[end_frame_index[i] - clip_length:end_frame_index[i], :, :], random_scale = 1)
            if not crop_flag:
                continue
            radius_clip_1_4 = radius_clip // 4
            print('Cropping {}/{} clip from video:{}'.format(i, video_clip_num, video_name))
            res_face_clip_dir = os.path.join(crop_face_video_dir, str(i).zfill(6))
            if not os.path.exists(res_face_clip_dir):
                os.mkdir(res_face_clip_dir)
                
            for frame_index in range(end_frame_index[i] - clip_length, end_frame_index[i]):
                source_frame_path = os.path.join(frame_dir, str(frame_index).zfill(6) + '.jpg')
                source_frame_data = cv2.imread(source_frame_path)
                frame_landmark = landmark_openface_data[frame_index, :, :]
                crop_face_data = source_frame_data[
                                    frame_landmark[29, 1] - radius_clip:frame_landmark[29, 1] + radius_clip * 2 + radius_clip_1_4,
                                    frame_landmark[33, 0] - radius_clip - radius_clip_1_4:frame_landmark[33, 0] + radius_clip + radius_clip_1_4,
                                    :].copy()
                res_crop_face_frame_path = os.path.join(res_face_clip_dir, str(frame_index).zfill(6) + '.jpg')
                if os.path.exists(res_crop_face_frame_path):
                    os.remove(res_crop_face_frame_path)
                try:
                    cv2.imwrite(res_crop_face_frame_path, crop_face_data)
                except cv2.error:
                    print("Frame doesn't exist or crop issue! Skipping.....")


# Production-ready batch processor
class FaceCroppingBatchProcessor:
    """
    Production-ready class for batch processing face cropping across multiple datasets.
    """
    
    def __init__(self, max_video_workers=4, max_clip_workers=2, max_frame_workers=4):
        """Initialize the batch processor."""
        self.max_video_workers = max_video_workers
        self.max_clip_workers = max_clip_workers
        self.max_frame_workers = max_frame_workers
        
        print(f"Face Cropping Batch Processor initialized:")
        print(f"  Video workers: {max_video_workers}")
        print(f"  Clip workers: {max_clip_workers}")
        print(f"  Frame workers: {max_frame_workers}")
        
        self.stats = {
            'total_videos_processed': 0,
            'total_clips_processed': 0,
            'total_processing_time': 0,
            'batch_count': 0
        }
    
    def process_dataset(self, openface_landmark_dir, video_frame_dir, res_crop_face_dir, clip_length):
        """Process a complete dataset."""
        start_time = time.time()
        
        result = crop_face_according_openfaceLM_async(
            openface_landmark_dir, video_frame_dir, res_crop_face_dir, clip_length,
            self.max_video_workers
        )
        
        # Update statistics
        if result['success']:
            self.stats['total_videos_processed'] += result['videos_processed']
            self.stats['total_clips_processed'] += result['clips_processed']
        
        self.stats['total_processing_time'] += result['processing_time']
        self.stats['batch_count'] += 1
        
        return result
    
    def get_stats(self):
        """Get processing statistics."""
        stats = self.stats.copy()
        if stats['total_processing_time'] > 0:
            stats['average_videos_per_sec'] = stats['total_videos_processed'] / stats['total_processing_time']
            stats['average_clips_per_sec'] = stats['total_clips_processed'] / stats['total_processing_time']
        return stats


if __name__ == '__main__':
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Parallelized Face Cropping")
    parser.add_argument('--openface_landmark_dir', required=True, help='OpenFace landmark directory')
    parser.add_argument('--video_frame_dir', required=True, help='Video frame directory')
    parser.add_argument('--res_crop_face_dir', required=True, help='Output cropped face directory')
    parser.add_argument('--clip_length', type=int, default=5, help='Clip length')
    parser.add_argument('--max_video_workers', type=int, default=4, help='Max video workers')
    parser.add_argument('--max_clip_workers', type=int, default=2, help='Max clip workers')
    parser.add_argument('--max_frame_workers', type=int, default=4, help='Max frame workers')
    parser.add_argument('--sequential', action='store_true', help='Use sequential processing')
    
    args = parser.parse_args()
    
    if args.sequential:
        crop_face_according_openfaceLM_sequential(
            args.openface_landmark_dir,
            args.video_frame_dir,
            args.res_crop_face_dir,
            args.clip_length
        )
    else:
        crop_face_according_openfaceLM_parallel(
            args.openface_landmark_dir,
            args.video_frame_dir,
            args.res_crop_face_dir,
            args.clip_length,
            args.max_video_workers,
            args.max_clip_workers,
            args.max_frame_workers
        )