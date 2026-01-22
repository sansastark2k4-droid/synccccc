import os
import sys
import shutil
import subprocess
import logging
import argparse
import multiprocessing
import traceback
import time
import requests
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to sys.path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import DINetTrainingOptions
from data_processing import (extract_audio, extract_video_frame,
                             generate_training_json)
from data_processing_crop_face import crop_face_according_openfaceLM_parallel
from data_processing_deepspeech import extract_deep_speech
from dinet_utils.landmark_extractor_v3 import extract_and_save_face_landmarks_dir
from gcs_manager import GCSManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Global worker function for training (Must remain global for multiprocessing)
def run_training_worker_safe(opt_dict, iterations, expected_output_path):
    """
    Global worker function for training.
    Executes training and verifies the output file exists to confirm success.
    """
    import sys
    import argparse
    import os
    
    try:
        from train_DINet_clip_original_DS_AMP_FT_parallel_detach import dinet_fine_tuning
        
        # Reconstruct the Namespace object
        opt = argparse.Namespace(**opt_dict)
        
        # Run training
        dinet_fine_tuning(opt, iterations)
        
        # Check if the model was saved
        if os.path.exists(expected_output_path):
            sys.exit(0) # True Success
        else:
            print(f"TRAIN_WORKER_FAIL: Training finished but output {expected_output_path} is missing. Likely caught OOM.", file=sys.stderr)
            sys.exit(1) # Force Failure to trigger retry
        
    except Exception as e:
        print(f"TRAIN_WORKER_FAIL: {str(e)}", file=sys.stderr)
        sys.exit(1) # Failure

class LipSyncPipeline:
    """
    A comprehensive pipeline for lip-sync model training (fine-tuning).
    """
    def __init__(self, ds_model: object = None):
        logger.debug(f"INIT_001: Initializing LipSyncPipeline")
        
        # Initialize Training Options
        try:
            training_opt_parser = DINetTrainingOptions()
            self.training_opt = training_opt_parser.parse_args()
            logger.debug(f"INIT_011: DINetTrainingOptions initialized successfully")
        except Exception as e:
            logger.error(f"INIT_012: Failed to initialize DINetTrainingOptions: {str(e)}")
            self.training_opt = None

        self.backend_api_token = "12AZPNsO3X8Rr7ejrRZs74ZOrUXeN04i"
        self.project_id = None
        self.source_landmarks_csv = None

        # Initialize GCS Manager
        try:
            self.gcs_manager = GCSManager()
            logger.debug(f"INIT_014: GCSManager initialized successfully for bucket={self.gcs_manager.bucket_name}")
        except Exception as e:
            logger.error(f"INIT_015: Failed to initialize GCSManager: {str(e)}")
            self.gcs_manager = None
            
        # Placeholder for inference options (required for DeepSpeech extraction call)
        try:
            class InferenceConfig:
                def __init__(self):
                    self.deepspeech_model_path = "/app/data/models/lipsync/output_graph.pb"
            self.inference_opt = InferenceConfig()
        except Exception:
            self.inference_opt = None

    def _setup_directories(self):
        """Create necessary directories for the pipeline."""
        directories = [
            self.local_data_dir,
            self.output_dir,
        ]
        for directory in directories:
            try:
                os.makedirs(directory, exist_ok=True)
            except OSError as e:
                logger.error(f"DIR_003: Failed to create directory {directory}: {str(e)}")
                raise RuntimeError(f"System error: Could not create directory {directory}") from e

    def download_file_with_wget(self, url, local_path):
        """Downloads a file from a URL to a local path using wget."""
        if not shutil.which("wget"):
            logger.error(f"DOWNLOAD_002: wget is not installed")
            return False

        command = ["wget", "-O", local_path, url]
        
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"DOWNLOAD_007: wget failed with exit code {e.returncode} - url={url}, error={e.stderr}")
            return False
        except Exception as e:
            logger.error(f"DOWNLOAD_008: Unexpected error during download - url={url}: {str(e)}")
            return False

    def _run_command(self, command: str, cwd: str = None):
        """Execute shell command with error handling."""
        try:
            subprocess.run(command, shell=True, check=True, cwd=cwd)
        except subprocess.CalledProcessError as e:
            logger.error(f"CMD_003: Command failed with exit code {e.returncode}: {command}")
            raise RuntimeError(f"Shell command failed: {command}") from e

    def setup_intermediate_project_directories(self):
        # Initialize paths
        self.local_data_dir = f"./asserts/{self.project_id}_local_data"
        self.output_dir = f'./asserts/{self.project_id}_inference_result'
        
        # Setup directories
        self._setup_directories()

    def get_video_fps(self, file_path):
        """Helper method to extract FPS using ffprobe."""
        cmd = [
            'ffprobe', 
            '-v', 'error', 
            '-select_streams', 'v:0', 
            '-show_entries', 'stream=r_frame_rate', 
            '-of', 'json', 
            file_path
        ]
        
        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffprobe failed: {result.stderr}")
                
            data = json.loads(result.stdout)
            if 'streams' not in data or not data['streams']:
                raise ValueError("No video streams found")
                
            r_frame_rate = data['streams'][0]['r_frame_rate']
            num, den = map(int, r_frame_rate.split('/'))
            return num / den
            
        except Exception as e:
            raise ValueError(f"Could not extract metadata: {str(e)}")
    
    def process_video_fps(self, input_video_path):
        """
        Checks video FPS. If != 25, handles conversion or rejection.
        """
        if not os.path.exists(input_video_path):
            raise FileNotFoundError(f"Input file not found: {input_video_path}")
    
        fps = self.get_video_fps(input_video_path)
        logger.info(f"Detected FPS: {fps:.2f}")
    
        if fps < 25:
            # Strictly reject low FPS
            raise ValueError(f"Input video frame rate ({fps:.2f} FPS) is lower than required 25 FPS.")
        
        elif fps > 25:
            logger.info("FPS is higher than 25. Downsampling...")
            dir_name, file_name = os.path.split(input_video_path)
            temp_output_path = os.path.join(dir_name, f"temp_{file_name}")
            
            try:
                subprocess.run([
                    'ffmpeg', '-y', '-i', input_video_path, 
                    '-r', '25', '-c:v', 'libx264', '-crf', '23', 
                    '-c:a', 'copy', '-loglevel', 'error', 
                    temp_output_path
                ], check=True)
                
                os.remove(input_video_path)
                os.rename(temp_output_path, input_video_path)
                return input_video_path
            except subprocess.CalledProcessError as e:
                if os.path.exists(temp_output_path): os.remove(temp_output_path)
                raise RuntimeError(f"FFmpeg conversion failed: {str(e)}")
            
        return input_video_path

    def _train_model(self, json_path: str, ft_epochs: int, initial_batch_size=4):
        """Train model using isolated subprocesses with retry logic."""
        logger.debug(f"TRAIN_001: Starting model training - json_path={json_path}")

        # Define paths
        pretrained_syncnet_path = "/app/data/models/lipsync/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth"
        pretrained_frame_dinet_path = "/app/data/models/lipsync/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth"

        result_path = "./asserts/training_model_weight/clip_training_256"
        fine_tuned_DINet_path = f"./asserts/training_model_weight/clip_training_256/netG_model_epoch_{self.project_id}_source_ft.pt"

        os.makedirs(result_path, exist_ok=True)

        # Environment Variables
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_P2P_LEVEL"] = "NVL"
        os.environ["NCCL_IB_DISABLE"] = "1"
        os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        # Retry loop for batch sizes
        for current_batch_size in range(initial_batch_size, 0, -1):
            iterations = 1600 - (130 * current_batch_size)
            logger.info(f"TRAIN_LOOP: Spawning training process. Batch Size: {current_batch_size}")

            # Cleanup stale file
            if os.path.exists(fine_tuned_DINet_path):
                try:
                    os.remove(fine_tuned_DINet_path)
                except OSError:
                    pass

            # Update Options
            self.training_opt.batch_size = current_batch_size
            self.training_opt.train_data = json_path
            self.training_opt.focus_video_name = self.project_id
            self.training_opt.augment_num = 7000
            self.training_opt.mouth_region_size = 256
            self.training_opt.pretrained_syncnet_path = pretrained_syncnet_path
            self.training_opt.pretrained_frame_DINet_path = pretrained_frame_dinet_path
            self.training_opt.result_path = result_path
            self.training_opt.start_epoch = 0
            self.training_opt.end_epoch = 1
            self.training_opt.lr_g = 0.00005
            self.training_opt.lamb_perception = 10
            self.training_opt.lamb_syncnet_perception = 0.15
            
            # Enable TREPA temporal consistency loss
            self.training_opt.use_trepa = True
            self.training_opt.lamb_trepa = 0.5
            self.training_opt.clip_length = 16

            # Spawn Process
            ctx = multiprocessing.get_context('spawn')
            p = ctx.Process(target=run_training_worker_safe, args=(vars(self.training_opt), iterations, fine_tuned_DINet_path))
            p.start()
            p.join()
            
            if p.exitcode == 0:
                logger.info(f"TRAIN_SUCCESS: Training completed with batch_size={current_batch_size}")
                return fine_tuned_DINet_path
            else:
                logger.warning(f"TRAIN_FAIL: Process exited with code {p.exitcode}. Retrying...")
                
        raise RuntimeError("Model fine-tuning failed for all attempted batch sizes.")

    def data_preprocess_and_fine_tune(self, source_video_path: str, ft_epochs: int):
        """Prepare training data and train the model."""
        source_clip_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}'

        try:
            os.makedirs(source_clip_dir, exist_ok=True)
            shutil.copy(source_video_path, source_clip_dir)
        except Exception as e:
            raise RuntimeError(f"Failed to copy source video: {str(e)}")

        # 1. Extract landmarks
        logger.debug(f"FT_007: Starting landmark extraction")
        le_csv_path_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm'
        try:
            result_csv_paths = extract_and_save_face_landmarks_dir(source_clip_dir=source_clip_dir, csv_path_dir=le_csv_path_dir)
            facial_landmarks_csv_path = os.path.normpath(os.path.join(os.getcwd(), f"./asserts/{self.project_id}.csv"))
            shutil.copy(result_csv_paths[0], facial_landmarks_csv_path)
            self.source_landmarks_csv = facial_landmarks_csv_path
        except Exception as e:
            raise RuntimeError(f"Failed to extract landmarks: {str(e)}")

        # 2. Extract Frames
        video_frame_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_frame'
        try:
            extract_video_frame(source_video_dir=source_clip_dir, res_video_frame_dir=video_frame_dir)
        except Exception as e:
            raise RuntimeError(f"Failed to extract video frames: {str(e)}")

        # 3. Extract Audio
        audio_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_audio'
        try:
            extract_audio(source_video_dir=source_clip_dir, res_audio_dir=audio_dir)
        except Exception as e:
            raise RuntimeError(f"Failed to extract audio: {str(e)}")

        # 4. Extract DeepSpeech
        deepspeech_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_deepspeech'
        try:
            extract_deep_speech(audio_dir, deepspeech_dir, self.inference_opt.deepspeech_model_path, parallel=True, max_batch_size=2, max_workers=4)
        except Exception as e:
            raise RuntimeError(f"Failed to extract DeepSpeech features: {str(e)}")

        # 5. Crop Face
        crop_face_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_crop_face'
        try:
            crop_face_according_openfaceLM_parallel(
                openface_landmark_dir=le_csv_path_dir,
                video_frame_dir=video_frame_dir, 
                res_crop_face_dir=crop_face_dir, clip_length=16,
                max_video_workers=4, max_clip_workers=2, max_frame_workers=4, progress_callback=None
            )
        except Exception as e:
            raise RuntimeError(f"Failed to crop faces: {str(e)}")

        # 6. Copy Augmentation Data (use 16-frame version for TREPA)
        augmentation_set = 'augmentation_set_small_16f'
        try:
            self._run_command(f"cp -r ./asserts/{augmentation_set}/split_video_25fps_crop_face/* {crop_face_dir}")
            self._run_command(f"cp -r ./asserts/{augmentation_set}/split_video_25fps_deepspeech/* {deepspeech_dir}")
        except Exception as e:
             raise RuntimeError(f"Failed to transfer augmentation data: {str(e)}")

        # 7. Generate JSON
        json_path = f'./asserts/training_data/jsons_ds/training_json_{self.project_id}.json'
        os.makedirs('./asserts/training_data/jsons_ds', exist_ok=True)
        try:
            generate_training_json(crop_face_dir=crop_face_dir, deep_speech_dir=deepspeech_dir, clip_length=16, res_json_path=json_path)
        except Exception as e:
             raise RuntimeError(f"Failed to generate training JSON: {str(e)}")

        # 8. Train
        try:
            self._train_model(json_path, ft_epochs)
        except Exception as e:
            raise RuntimeError(f"Training loop failed: {str(e)}")

    def get_fine_tuned_checkpoint(self, source_video_path):
        """Create fine-tuned checkpoint."""
        checkpoint_result_path = os.path.normpath(os.path.join(os.getcwd(), f"./asserts/training_model_weight/clip_training_256"))
        ft_pth_basename = 'netG_model_epoch_{}_source_ft.pt'.format(self.project_id)
        ft_local_path = os.path.join(checkpoint_result_path, ft_pth_basename)
        
        self.data_preprocess_and_fine_tune(source_video_path, 1)
        
        if not os.path.exists(ft_local_path):
            raise FileNotFoundError(f"Training completed but checkpoint not found at {ft_local_path}")
            
        return ft_local_path

    def delete_all_intermediate_files(self):
        """Delete all intermediate files created during processing."""
        if not self.project_id:
            return

        logger.debug(f"CLEANUP_001: Starting cleanup for {self.project_id}")
        
        # List of paths/patterns to delete
        paths = [
            self.local_data_dir,
            self.output_dir,
            f'./asserts/training_data/split_video_25fps_{self.project_id}',
            f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm',
            f'./asserts/training_data/split_video_25fps_{self.project_id}_frame',
            f'./asserts/training_data/split_video_25fps_{self.project_id}_audio',
            f'./asserts/training_data/split_video_25fps_{self.project_id}_deepspeech',
            f'./asserts/training_data/split_video_25fps_{self.project_id}_crop_face',
            f'./asserts/training_data/jsons_ds/training_json_{self.project_id}.json',
            f"./asserts/training_model_weight/clip_training_256/netG_model_epoch_{self.project_id}_source_ft.pt",
            f'./asserts/training_data/segment_landmarks_{self.project_id}'
        ]
        
        for path in paths:
            try:
                if os.path.isfile(path):
                    os.remove(path)
                elif os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
            except Exception as e:
                logger.warning(f"CLEANUP_WARN: Failed to remove {path}: {str(e)}")

    def run_fine_tuning(self, request: dict) -> Dict:
        """
        Run the lipsync fine_tuning pipeline.
        Returns a dictionary suitable for API response (status, data/error).
        """
        logger.info(f"PIPELINE: Starting fine_tuning pipeline.")
        start_time = time.time()

        # --- 1. Request Validation ---
        self.project_id = request.get("project_id")
        video_url = request.get("source_video_url")

        if not self.project_id:
            return {
                "status": 400, 
                "message": "Missing 'project_id' in request.", 
                "error": "Validation Error"
            }
        
        if not video_url:
            return {
                "status": 400, 
                "message": "Missing 'source_video_url' in request.", 
                "error": "Validation Error"
            }

        try:
            # --- 2. Environment Setup ---
            try:
                self.setup_intermediate_project_directories()
            except Exception as e:
                logger.error(f"Setup Error: {traceback.format_exc()}")
                return {
                    "status": 500, 
                    "message": f"Failed to setup workspace directories: {str(e)}", 
                    "error": "System Error"
                }

            # --- 3. Asset Download ---
            source_video_path = f"{self.local_data_dir}/{self.project_id}.mp4"
            logger.info(f"Downloading source video from {video_url}")
            
            if not self.download_file_with_wget(video_url, source_video_path):
                return {
                    "status": 400, 
                    "message": "Failed to download source video. Please check the URL.", 
                    "error": "Download Error"
                }

            # --- 4. Video Pre-processing (FPS Check) ---
            try:
                source_video_path_25fps = self.process_video_fps(source_video_path)
            except ValueError as ve:
                # Client error: Video quality issue
                return {
                    "status": 400, 
                    "message": str(ve), 
                    "error": "Video Quality Error"
                }
            except Exception as e:
                logger.error(f"FPS Processing Error: {traceback.format_exc()}")
                return {
                    "status": 500, 
                    "message": f"Failed to process video FPS: {str(e)}", 
                    "error": "Processing Error"
                }

            # --- 5. Training / Fine-tuning ---
            try:
                logger.info("Starting model fine-tuning...")
                ft_local_path = self.get_fine_tuned_checkpoint(source_video_path_25fps)
            except Exception as e:
                logger.error(f"Training Error: {traceback.format_exc()}")
                return {
                    "status": 500, 
                    "message": f"Model training failed: {str(e)}", 
                    "error": "Training Error"
                }

            # --- 6. Upload Results to GCS ---
            if not self.gcs_manager:
                return {
                    "status": 500, 
                    "message": "GCS Manager not initialized. Cannot upload results.", 
                    "error": "Configuration Error"
                }

            try:
                logger.info("Uploading assets to GCS...")
                
                # Upload Checkpoint
                ckpt_filename = os.path.basename(ft_local_path)
                remote_ckpt_path = f"{self.gcs_manager.bucket_path}/{self.project_id}/{ckpt_filename}"
                ckpt_url = self.gcs_manager.upload_file(ft_local_path, remote_ckpt_path)
                
                if not ckpt_url:
                    raise Exception("Failed to upload checkpoint file")

                # Upload Landmarks CSV
                csv_url = None
                if self.source_landmarks_csv and os.path.exists(self.source_landmarks_csv):
                    csv_filename = os.path.basename(self.source_landmarks_csv)
                    remote_csv_path = f"{self.gcs_manager.bucket_path}/{self.project_id}/{csv_filename}"
                    csv_url = self.gcs_manager.upload_file(self.source_landmarks_csv, remote_csv_path)

            except Exception as e:
                logger.error(f"Upload Error: {traceback.format_exc()}")
                return {
                    "status": 500, 
                    "message": f"Failed to upload results to cloud storage: {str(e)}", 
                    "error": "Storage Error"
                }

            # --- 7. Success Response ---
            logger.info(f"Fine-tuning completed successfully in {time.time() - start_time:.2f}s")
            
            return {
                "status": 200,
                "data": {
                    "project_id": self.project_id,
                    "checkpoint_url": ckpt_url,
                    "path_to_csv": csv_url
                }
            }

        except Exception as e:
            # Catch-all for anything missed above
            logger.critical(f"Unhandled Pipeline Error: {traceback.format_exc()}")
            return {
                "status": 500, 
                "message": f"An unexpected internal error occurred: {str(e)}", 
                "error": "Internal Server Error"
            }
        
        finally:
            # --- 8. Cleanup (Always Run) ---
            try:
                self.delete_all_intermediate_files()
            except Exception as e:
                logger.error(f"Cleanup Error: {str(e)}")

if __name__ == "__main__":
    logger.debug(f"MAIN_001: Script started")
    
    deepspeech_model_path = "/app/data/models/lipsync/output_graph.pb"
    from dinet_utils.deep_speech_tf2 import DeepSpeech 

    # Check if model file exists before initializing to avoid vague errors
    if os.path.exists(deepspeech_model_path):
        ds_model = DeepSpeech(deepspeech_model_path)
    else:
        print(f"Warning: DeepSpeech model not found at {deepspeech_model_path}. Running without it (Inference might fail, Training might be okay if it loads internally).")
        ds_model = None
    
    ds_model = DeepSpeech(deepspeech_model_path)
    lipsync_pipeline = LipSyncPipeline(ds_model=ds_model)
    

    ft_request = {
            "project_id": "banushree_v3",
            "source_video_url": "https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/test_data/dec_2/banushree_talking_HD_25fps.mp4"
        }

    print(lipsync_pipeline.run_fine_tuning(ft_request))