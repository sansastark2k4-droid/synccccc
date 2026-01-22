import glob
import os
import subprocess
import cv2
import numpy as np
import json
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from dinet_utils.data_processing import load_landmark_openface,compute_crop_radius
from dinet_utils.deep_speech_tf2 import DeepSpeech

import soundfile as sf
import torch

from config.config import DataProcessingOptions

def extract_deep_speech_parallel(audio_dir, res_deep_speech_dir, deep_speech_model_path, 
                                 max_batch_size=4, max_workers=2):
    """
    Parallelized version of extract_deep_speech using optimized batch processing.
    
    Args:
        audio_dir: Directory containing .wav files
        res_deep_speech_dir: Output directory for DeepSpeech features
        deep_speech_model_path: Path to DeepSpeech model
        max_batch_size: Maximum number of audio files to process in one batch
        max_workers: Maximum number of worker threads
    """
    print(f"Starting parallelized DeepSpeech feature extraction...")
    start_time = time.time()
    
    if not os.path.exists(res_deep_speech_dir):
        os.makedirs(res_deep_speech_dir, exist_ok=True)
    
    # Get all audio files and filter out already processed ones
    wav_path_list = glob.glob(os.path.join(audio_dir, '*.wav'))
    
    # Filter out files that already have features extracted
    files_to_process = []
    skipped_count = 0
    
    for wav_path in wav_path_list:
        video_name = os.path.basename(wav_path).replace('.wav', '')
        res_dp_path = os.path.join(res_deep_speech_dir, video_name + '_deepspeech.txt')
        
        if os.path.exists(res_dp_path):
            print(f"DS for {video_name} exists! Skipping.....")
            skipped_count += 1
        else:
            files_to_process.append((wav_path, res_dp_path, video_name))
    
    if not files_to_process:
        print("All DeepSpeech features already extracted!")
        return
    
    print(f"Found {len(wav_path_list)} audio files, {skipped_count} already processed")
    print(f"Processing {len(files_to_process)} remaining files...")
    
    # Initialize DeepSpeech model once (with warmup)
    print("Initializing DeepSpeech model...")
    model_init_start = time.time()
    ds_model = DeepSpeech(deep_speech_model_path, max_batch_size=max_batch_size)
    model_init_time = time.time() - model_init_start
    print(f"✓ DeepSpeech model ready in {model_init_time:.2f}s")
    
    # Process files in batches
    processing_start = time.time()
    processed_count = 0

    # Split files into batches
    batches = [files_to_process[i:i + max_batch_size] 
               for i in range(0, len(files_to_process), max_batch_size)]
    
    print(f"Processing {len(batches)} batches with max batch size {max_batch_size}")
    
    # Use ThreadPoolExecutor for parallel batch processing
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all batch jobs
        future_to_batch = {
            executor.submit(process_deepspeech_batch, ds_model, batch, batch_idx): batch_idx 
            for batch_idx, batch in enumerate(batches)
        }
        
        # Process completed batches
        for future in as_completed(future_to_batch):
            batch_idx = future_to_batch[future]
            try:
                batch_results = future.result()
                processed_count += len(batch_results)
                
                # Save results
                for (wav_path, res_dp_path, video_name), features in batch_results:
                    if features is not None:
                        np.savetxt(res_dp_path, features)
                        print(f"✓ Saved features for {video_name}")
                    else:
                        print(f"✗ Failed to process {video_name}")
                        
            except Exception as e:
                print(f"Batch {batch_idx} failed: {e}")
    
    processing_time = time.time() - processing_start
    total_time = time.time() - start_time
    
    # Performance summary
    print("\n" + "="*50)
    print("DEEPSPEECH EXTRACTION SUMMARY")
    print("="*50)
    print(f"Model initialization:    {model_init_time:.2f}s")
    print(f"Processing time:         {processing_time:.2f}s")
    print(f"Total time:              {total_time:.2f}s")
    print(f"Files processed:         {processed_count}")
    print(f"Files skipped:           {skipped_count}")
    print(f"Processing rate:         {processed_count/processing_time:.1f} files/sec")
    print(f"Batches processed:       {len(batches)}")
    print(f"Average batch time:      {processing_time/len(batches):.2f}s")
    print("="*50)


def process_deepspeech_batch(ds_model, file_batch, batch_idx):
    """
    Process a batch of audio files using the pre-initialized DeepSpeech model.
    
    Args:
        ds_model: Pre-initialized DeepSpeech model
        file_batch: List of (wav_path, res_dp_path, video_name) tuples
        batch_idx: Batch index for logging
        
    Returns:
        List of (file_info, features) tuples
    """
    print(f"Processing batch {batch_idx} with {len(file_batch)} files...")
    batch_start = time.time()
    
    try:
        # Extract just the audio paths for batch processing
        audio_paths = [wav_path for wav_path, _, _ in file_batch]
        
        # Process batch using optimized DeepSpeech
        batch_features = ds_model.compute_audio_features_batch(audio_paths)
        
        # Pair results with file info
        results = []
        for file_info, features in zip(file_batch, batch_features):
            results.append((file_info, features))
        
        batch_time = time.time() - batch_start
        print(f"✓ Batch {batch_idx} completed in {batch_time:.2f}s ({len(file_batch)/batch_time:.1f} files/sec)")
        
        return results
        
    except Exception as e:
        print(f"✗ Batch {batch_idx} failed: {e}")
        # Fallback to individual processing
        return process_deepspeech_batch_fallback(ds_model, file_batch, batch_idx)


def process_deepspeech_batch_fallback(ds_model, file_batch, batch_idx):
    """
    Fallback method to process files individually when batch processing fails.
    """
    print(f"Using fallback individual processing for batch {batch_idx}...")
    results = []
    
    for wav_path, res_dp_path, video_name in file_batch:
        try:
            print(f"Processing {video_name} individually...")
            features = ds_model.compute_audio_feature(wav_path)
            results.append(((wav_path, res_dp_path, video_name), features))
        except Exception as e:
            print(f"Failed to process {video_name}: {e}")
            results.append(((wav_path, res_dp_path, video_name), None))
    
    return results


def extract_deep_speech_async(audio_dir, res_deep_speech_dir, deep_speech_model_path,
                             max_batch_size=4, progress_callback=None):
    """
    Asynchronous version with progress callback for integration into larger pipelines.
    
    Args:
        audio_dir: Directory containing .wav files
        res_deep_speech_dir: Output directory
        deep_speech_model_path: Path to DeepSpeech model
        max_batch_size: Batch size for processing
        progress_callback: Optional callback function for progress updates
    """
    def progress_update(current, total, message=""):
        if progress_callback:
            progress_callback(current, total, message)
        else:
            print(f"Progress: {current}/{total} - {message}")
    
    print("Starting asynchronous DeepSpeech extraction...")
    
    if not os.path.exists(res_deep_speech_dir):
        os.makedirs(res_deep_speech_dir, exist_ok=True)
    
    # Get files to process
    wav_path_list = glob.glob(os.path.join(audio_dir, '*.wav'))
    files_to_process = []
    
    for wav_path in wav_path_list:
        video_name = os.path.basename(wav_path).replace('.wav', '')
        res_dp_path = os.path.join(res_deep_speech_dir, video_name + '_deepspeech.txt')
        
        if not os.path.exists(res_dp_path):
            files_to_process.append((wav_path, res_dp_path, video_name))
    
    total_files = len(files_to_process)
    if total_files == 0:
        progress_update(0, 0, "All files already processed")
        return
    
    progress_update(0, total_files, "Initializing model...")
    
    # Initialize model
    ds_model = DeepSpeech(deep_speech_model_path, max_batch_size=max_batch_size)
    
    # Process in batches
    processed = 0
    batches = [files_to_process[i:i + max_batch_size] 
               for i in range(0, len(files_to_process), max_batch_size)]
    
    for batch_idx, batch in enumerate(batches):
        progress_update(processed, total_files, f"Processing batch {batch_idx+1}/{len(batches)}")
        
        try:
            batch_results = process_deepspeech_batch(ds_model, batch, batch_idx)
            
            # Save results
            for (wav_path, res_dp_path, video_name), features in batch_results:
                if features is not None:
                    np.savetxt(res_dp_path, features)
                processed += 1
                progress_update(processed, total_files, f"Completed {video_name}")
                
        except Exception as e:
            print(f"Batch {batch_idx} error: {e}")
            processed += len(batch)  # Count as processed even if failed
    
    progress_update(total_files, total_files, "DeepSpeech extraction completed!")


# Enhanced version of the original function with backward compatibility
def extract_deep_speech(audio_dir, res_deep_speech_dir, deep_speech_model_path, 
                       parallel=True, max_batch_size=4, max_workers=2):
    """
    Enhanced extract_deep_speech with optional parallelization.
    
    Args:
        audio_dir: Directory containing .wav files
        res_deep_speech_dir: Output directory for DeepSpeech features
        deep_speech_model_path: Path to DeepSpeech model
        parallel: Whether to use parallel processing (default: True)
        max_batch_size: Maximum batch size for parallel processing
        max_workers: Maximum number of worker threads
    """
    if parallel:
        # Use the new parallelized version
        extract_deep_speech_parallel(
            audio_dir, res_deep_speech_dir, deep_speech_model_path, 
            max_batch_size, max_workers
        )
    else:
        # Use the original sequential version for compatibility
        extract_deep_speech_sequential(audio_dir, res_deep_speech_dir, deep_speech_model_path)


def extract_deep_speech_sequential(audio_dir, res_deep_speech_dir, deep_speech_model_path):
    """
    Original sequential implementation for backward compatibility.
    """
    print("Using sequential DeepSpeech extraction...")
    
    if not os.path.exists(res_deep_speech_dir):
        os.mkdir(res_deep_speech_dir)
    
    DSModel = DeepSpeech(deep_speech_model_path, max_batch_size=1)
    
    wav_path_list = glob.glob(os.path.join(audio_dir, '*.wav'))
    
    for i, wav_path in enumerate(wav_path_list):
        video_name = os.path.basename(wav_path).replace('.wav', '')
        res_dp_path = os.path.join(res_deep_speech_dir, video_name + '_deepspeech.txt')
        
        if os.path.exists(res_dp_path):
            print(f"DS for {video_name} exists! Skipping.....")
            continue
            
        print(f'Extract deep speech feature from audio: {video_name} ({i+1}/{len(wav_path_list)})')
        
        try:
            ds_feature = DSModel.compute_audio_feature(wav_path)
            np.savetxt(res_dp_path, ds_feature)
        except Exception as e:
            print(f"Error processing {video_name}: {e}")


# Production-ready batch processor for large datasets
class DeepSpeechBatchProcessor:
    """
    Production-ready class for batch processing large numbers of audio files.
    Suitable for data preprocessing pipelines.
    """
    
    def __init__(self, model_path, max_batch_size=4, max_workers=2):
        """Initialize the batch processor with a persistent model."""
        print("Initializing DeepSpeech Batch Processor...")
        self.model_path = model_path
        self.max_batch_size = max_batch_size
        self.max_workers = max_workers
        
        # Initialize model once
        init_start = time.time()
        self.ds_model = DeepSpeech(model_path, max_batch_size=max_batch_size)
        init_time = time.time() - init_start
        
        print(f"✓ Batch processor ready in {init_time:.2f}s")
        self.stats = {
            'total_processed': 0,
            'total_time': 0,
            'batch_times': [],
            'init_time': init_time
        }
    
    def process_directory(self, audio_dir, output_dir, file_pattern='*.wav'):
        """Process all audio files in a directory."""
        return extract_deep_speech_parallel(
            audio_dir, output_dir, self.model_path,
            self.max_batch_size, self.max_workers
        )
    
    def process_file_list(self, file_paths, output_dir):
        """Process a specific list of audio files."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # Prepare file list
        files_to_process = []
        for wav_path in file_paths:
            video_name = os.path.basename(wav_path).replace('.wav', '')
            res_dp_path = os.path.join(output_dir, video_name + '_deepspeech.txt')
            
            if not os.path.exists(res_dp_path):
                files_to_process.append((wav_path, res_dp_path, video_name))
        
        if not files_to_process:
            print("All files already processed!")
            return
        
        # Process in batches
        batches = [files_to_process[i:i + self.max_batch_size] 
                   for i in range(0, len(files_to_process), self.max_batch_size)]
        
        start_time = time.time()
        processed_count = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_batch = {
                executor.submit(process_deepspeech_batch, self.ds_model, batch, i): i 
                for i, batch in enumerate(batches)
            }
            
            for future in as_completed(future_to_batch):
                batch_idx = future_to_batch[future]
                try:
                    batch_results = future.result()
                    
                    for (wav_path, res_dp_path, video_name), features in batch_results:
                        if features is not None:
                            np.savetxt(res_dp_path, features)
                            processed_count += 1
                            
                except Exception as e:
                    print(f"Batch {batch_idx} failed: {e}")
        
        processing_time = time.time() - start_time
        self.stats['total_processed'] += processed_count
        self.stats['total_time'] += processing_time
        
        print(f"Processed {processed_count} files in {processing_time:.2f}s")
        return processed_count
    
    def get_stats(self):
        """Get processing statistics."""
        return self.stats.copy()


if __name__ == '__main__':
    # Test the parallelized extraction
    opt = DataProcessingOptions().parse_args()
    
    if opt.extract_deep_speech:
        # Use the enhanced version with parallelization
        extract_deep_speech(
            opt.audio_dir, 
            opt.deep_speech_dir, 
            opt.deep_speech_model,
            parallel=True,  # Enable parallelization
            max_batch_size=4,
            max_workers=2
        )