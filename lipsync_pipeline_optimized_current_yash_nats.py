
import sys
import os
# Add project root to sys.path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import time
import numpy as np
import json
import glob
import os
import cv2
import torch
import subprocess
import random

import io

import resampy

import asyncio

import librosa
import soundfile as sf
import numpy as np

from scipy.io import wavfile

from PIL import Image

from collections import OrderedDict, defaultdict
from pydub import AudioSegment
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from urllib.parse import urlparse

import torch.nn.functional as F

import shlex

from config.config import DINetInferenceOptions, DINetTrainingOptions

from models.DINet_onnx_compatible import DINet

from dinet_utils.deep_speech_tf2 import DeepSpeech
#from dinet_utils.deep_speech_tf2_v2 import DeepSpeech

from dinet_utils.wav_extractor import split_audio_to_chunks

from dinet_utils.data_processing import load_landmark_openface, compute_crop_radius
from dinet_utils.landmark_extractor_v3 import extract_and_save_face_landmarks_dir, setup_torchlm

from data_processing import extract_video_frame, extract_audio, generate_training_json
from data_processing_deepspeech import extract_deep_speech
from data_processing_crop_face import crop_face_according_openfaceLM_parallel

from train_DINet_clip_original_DS_AMP_FT_parallel_detach import dinet_fine_tuning

from genie_animation import apply_genie_animation

from utils.file_utils import split_landmarks_csv, split_video_and_landmarks
import cv2
import os
import sys
import time
import math
import glob
import pickle
import numpy as np
import subprocess
import logging
import shutil
import asyncio
import threading
import json
import base64
from concurrent.futures import ThreadPoolExecutor
import nats
from nats.errors import ConnectionClosedError, TimeoutError, NoRespondersError
from contextlib import contextmanager
import requests
from torch.amp import autocast
from torchcodec.decoders import VideoDecoder

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

class NatsStreamer:
    
    def __init__(self, nats_host="nats://0.0.0.0:4222"):
        self.nats_host = nats_host
        self.nc = None
        self.loop = None
        self.thread = None
        self.connected = threading.Event()
        self.js = None

    def start(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self.connected.wait(timeout=5)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())
        self.loop.run_forever()

    async def _connect(self):
        try:
            self.nc = await nats.connect(self.nats_host)
            self.js = self.nc.jetstream()
            
            # Create the stream if it doesn't exist
            try:
                await self.js.add_stream(name="LIPSYNC", subjects=["lipsync.job.>"])
                logger.info("Created/Verified JetStream stream 'LIPSYNC'")
            except Exception as e:
                logger.warning(f"Stream creation warning (might already exist): {e}")

            logger.info(f"Connected to NATS at {self.nats_host}")
            self.connected.set()
        except Exception as e:
            logger.error(f"Failed to connect to NATS: {e}")

    def publish(self, subject, payload):
        if self.loop and self.nc and self.nc.is_connected:
            # Use JetStream publish
            asyncio.run_coroutine_threadsafe(self.js.publish(subject, payload), self.loop)

    def flush(self):
        if self.loop and self.nc and self.nc.is_connected:
            future = asyncio.run_coroutine_threadsafe(self.nc.flush(), self.loop)
            try:
                future.result(timeout=5)
            except Exception as e:
                logger.error(f"Failed to flush NATS connection: {e}")

    def close(self):
        if self.loop:
            self.flush() # Ensure everything is sent
            asyncio.run_coroutine_threadsafe(self._close(), self.loop)
            
    async def _close(self):
        if self.nc:
            await self.nc.close()
        self.loop.stop()

# Profiling utilities
# Global timing storage
TIMING_DATA = {}

@contextmanager
def timer(name="Block", enabled=True):
    """Context manager for timing code blocks"""
    if enabled:
        start = time.time()
        logger.info(f"[TIMING] {name} - STARTED")
        try:
            yield
        finally:
            duration = time.time() - start
            TIMING_DATA[name] = round(duration, 4)
            logger.info(f"[TIMING] {name} - COMPLETED in {duration:.3f}s ({duration/60:.2f}m)")
    else:
        yield

# Add project root to path to ensure imports work correctly
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent  # lipsync -> project_root
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.file_utils import split_video

class LipSyncPipeline:
    """
    A comprehensive pipeline for lip-sync video generation using DINet.
    Handles video processing, model training, and inference in a structured way.
    """
    def __init__(self, ds_model: object = None):
        logger.debug(f"INIT_001: Initializing LipSyncPipeline for project_id=daemon")
        try:
            torch.cuda.empty_cache()
            logger.debug(f"INIT_002: CUDA cache cleared successfully")
        except Exception as e:
            logger.error(f"INIT_003: Failed to clear CUDA cache: {str(e)}")

        self.generation_start_time = 0

        # Model instances (initialized later)
        self.ds_model = ds_model
        self.dinet_model = None

        # Initialize models for inference
        # Create a configuration object with default values instead of using argparse
        try:
            class InferenceConfig:
                def __init__(self):
                    self.mouth_region_size = 256
                    self.mask = 'full_face'
                    #self.mask = 'lower_half'
                    self.source_channel = 3
                    self.batch_size = 4
                    self.ref_channel = 15  # 3 * 5 reference frames
                    self.audio_channel = 29  # DeepSpeech feature size
                    #self.deepspeech_model_path = "./asserts/training_model_weight/deep_speech_model/output_graph.pb"
                    self.deepspeech_model_path = "/app/data/models/lipsync/output_graph.pb"
                    self.video_format = "mp4"

            opt = InferenceConfig()
            opt.pretrained_clip_DINet_path = None

            self.inference_opt = opt
            logger.debug(f"INIT_009: InferenceConfig created successfully with deepspeech_model_path={opt.deepspeech_model_path}")
        except Exception as e:
            logger.error(f"INIT_010: Failed to create InferenceConfig: {str(e)}")
            self.inference_opt = None

        try:
            training_opt_parser = DINetTrainingOptions()
            self.training_opt = training_opt_parser.parse_args()
            logger.debug(f"INIT_011: DINetTrainingOptions initialized successfully")
        except Exception as e:
            logger.error(f"INIT_012: Failed to initialize DINetTrainingOptions: {str(e)}")
            self.training_opt = None

        self.backend_api_token = "12AZPNsO3X8Rr7ejrRZs74ZOrUXeN04i"
        logger.debug(f"INIT_013: LipSyncPipeline initialization completed for project_id=daemon")

        self.source_landmarks_csv = None

    def _setup_directories(self):
        """Create necessary directories for the pipeline."""
        logger.debug(f"DIR_001: Setting up directories for project_id={self.project_id}")

        directories = [
            self.local_data_dir,
            self.output_dir,
            self.landmark_cache_dir,
            self.deepspeech_cache_dir,
            self.video_frame_dir,
            #self.audio_frame_dir
        ]
        
        for directory in directories:
            try:
                os.makedirs(directory, exist_ok=True)
                logger.debug(f"DIR_002: Directory created/verified: {directory}")
            except Exception as e:
                logger.error(f"DIR_003: Failed to create directory {directory}: {str(e)}")
                raise

    def download_file_with_wget(self, url, local_path):
        """
        Downloads a file from a URL to a local path using the wget command.

        Args:
            url (str): The URL of the file to download.
            local_path (str): The local file path to save the downloaded file to.

        Returns:
            bool: True if the download was successful, False otherwise.
        """
        logger.debug(f"DOWNLOAD_001: Starting download - url={url}, local_path={local_path}")
        
        # Check if wget is installed on the system
        if not shutil.which("wget"):
            logger.error(f"DOWNLOAD_002: wget is not installed or not in system PATH")
            return False

        logger.debug(f"DOWNLOAD_003: wget found in system PATH")

        # Construct the wget command.
        # The -O option specifies the output file path.
        command = ["wget", "-O", local_path, url]
        logger.debug(f"DOWNLOAD_004: wget command constructed: {' '.join(command)}")

        try:
            # Execute the command.
            result = subprocess.run(
                command, 
                check=True, 
                capture_output=True, 
                text=True
            )
            logger.debug(f"DOWNLOAD_005: Download successful - local_path={local_path}")
            return True
        except FileNotFoundError as e:
            logger.error(f"DOWNLOAD_006: wget command not found: {str(e)}")
            return False
        except subprocess.CalledProcessError as e:
            logger.error(f"DOWNLOAD_007: wget failed with exit code {e.returncode} - url={url}, error={e.stderr}")
            return False
        except Exception as e:
            logger.error(f"DOWNLOAD_008: Unexpected error during download - url={url}: {str(e)}")
            return False

    def _run_command(self, command: str, cwd: str = None):
        """Execute shell command with error handling."""
        logger.debug(f"CMD_001: Executing command: {command}, cwd={cwd}")
        
        try:
            subprocess.run(command, shell=True, check=True, cwd=cwd)
            logger.debug(f"CMD_002: Command succeeded: {command}")
        except subprocess.CalledProcessError as e:
            logger.error(f"CMD_003: Command failed with exit code {e.returncode}: {command}, cwd={cwd}")
            raise e
        except Exception as e:
            logger.error(f"CMD_004: Unexpected error executing command {command}: {str(e)}")
            raise e

    def _process_audio_with_silence(self, answer_id: str, input_path: str) -> str:
        """Add silence padding to audio files based on answer type."""
        logger.debug(f"AUDIO_001: Processing audio with silence - answer_id={answer_id}, input_path={input_path}")
        
        if not os.path.exists(input_path):
            logger.error(f"AUDIO_002: Audio file not found: {input_path}")
            raise FileNotFoundError(f"Audio file not found: {input_path}")
        
        logger.debug(f"AUDIO_003: Audio file exists, determining silence padding for answer_id={answer_id}")
        
        if "welcome" in answer_id:
            prepend_ms, append_ms = 1500, 200
        else:
            prepend_ms, append_ms = 200, 200
        
        logger.debug(f"AUDIO_004: Silence padding set - prepend_ms={prepend_ms}, append_ms={append_ms}")

        try:
            original_audio = AudioSegment.from_file(input_path)
            logger.debug(f"AUDIO_005: Audio loaded successfully - duration={len(original_audio)}ms")
        except Exception as e:
            logger.error(f"AUDIO_006: Failed to load audio file {input_path}: {str(e)}")
            raise

        try:
            prepend_silence = AudioSegment.silent(duration=prepend_ms)
            append_silence = AudioSegment.silent(duration=append_ms)
            processed_audio = prepend_silence + original_audio + append_silence
            logger.debug(f"AUDIO_007: Silence padding applied - total_duration={len(processed_audio)}ms")
        except Exception as e:
            logger.error(f"AUDIO_008: Failed to add silence padding to audio: {str(e)}")
            raise

        try:
            directory = os.path.dirname(input_path)
            filename = os.path.basename(input_path)[:-4]
            base_name = os.path.splitext(filename)[0]
            output_filename = f"{base_name}_processed.wav"
            output_path = os.path.join(directory, output_filename)

            processed_audio.export(output_path, format="wav")
            logger.debug(f"AUDIO_009: Processed audio exported successfully - output_path={output_path}")
            return output_path
        except Exception as e:
            logger.error(f"AUDIO_010: Failed to export processed audio to {output_path}: {str(e)}")
            raise

    def _initialize_ds_model(self, opt):
        """Initialize DeepSpeech model"""
        logger.debug(f"DS_001: Initializing DeepSpeech model - model_path={opt.deepspeech_model_path}")
        
        try:
            if not os.path.exists(opt.deepspeech_model_path):
                logger.error(f"DS_002: DeepSpeech model file not found: {opt.deepspeech_model_path}")
                raise FileNotFoundError(f"DeepSpeech model file not found: {opt.deepspeech_model_path}")
            if self.ds_model is None:
                self.ds_model = DeepSpeech(opt.deepspeech_model_path)
                logger.debug(f"DS_003: DeepSpeech model initialized successfully and warmed up.")
            else:
                logger.debug(f"DS_003: DeepSpeech model already initialized and warmed up.")
        except Exception as e:
            logger.error(f"DS_004: Failed to initialize DeepSpeech model: {str(e)}")
            raise

    """
    def _initialize_dinet_model(self, opt):
        logger.debug(f"MODEL_001: Initializing DINet model - pretrained_path={opt.pretrained_clip_DINet_path}")
        
        try:
            if not os.path.exists(opt.pretrained_clip_DINet_path):
                logger.error(f"MODEL_002: DINet model file not found: {opt.pretrained_clip_DINet_path}")
                raise FileNotFoundError(f"DINet model file not found: {opt.pretrained_clip_DINet_path}")
            
            self.dinet_model = DINet(opt.source_channel, opt.ref_channel, opt.audio_channel).cuda()
            logger.debug(f"MODEL_003: DINet model architecture created - source_channel={opt.source_channel}, ref_channel={opt.ref_channel}, audio_channel={opt.audio_channel}")
        except Exception as e:
            logger.error(f"MODEL_004: Failed to create DINet model architecture: {str(e)}")
            raise

        try:
            state_dict = torch.load(opt.pretrained_clip_DINet_path, map_location=torch.device('cuda'))['state_dict']['net_g']
            self.dinet_model.load_state_dict(state_dict)
            logger.debug(f"MODEL_005: DINet state dict loaded successfully")
        except RuntimeError as e:
            logger.debug(f"MODEL_006: RuntimeError loading state dict, attempting with module prefix removal: {str(e)}")
            try:
                state_dict = torch.load(opt.pretrained_clip_DINet_path, map_location=torch.device('cuda'))['state_dict']['net_g']
                new_state_dict = OrderedDict()
                for k, v in state_dict.items():
                    name = k[7:]  # remove module.
                    new_state_dict[name] = v
                self.dinet_model.load_state_dict(new_state_dict)
                logger.debug(f"MODEL_007: DINet state dict loaded successfully after module prefix removal")
            except Exception as e2:
                logger.error(f"MODEL_008: Failed to load DINet state dict after module prefix removal: {str(e2)}")
                raise
        except Exception as e:
            logger.error(f"MODEL_009: Failed to load DINet state dict: {str(e)}")
            raise

        try:
            self.dinet_model.eval()
            logger.debug(f"MODEL_010: DINet model set to evaluation mode successfully")
        except Exception as e:
            logger.error(f"MODEL_011: Failed to set DINet model to eval mode: {str(e)}")
            raise
    """
    #"""
    def _initialize_dinet_model(self, opt):
        logger.debug(f"MODEL_001: Initializing DINet model - pretrained_path={opt.pretrained_clip_DINet_path}")
        
        try:
            if not os.path.exists(opt.pretrained_clip_DINet_path):
                logger.error(f"MODEL_002: DINet model file not found: {opt.pretrained_clip_DINet_path}")
                raise FileNotFoundError(f"DINet model file not found: {opt.pretrained_clip_DINet_path}")
            
            self.dinet_model = DINet(opt.source_channel, opt.ref_channel, opt.audio_channel).cuda()
            logger.debug(f"MODEL_003: DINet model architecture created - source_channel={opt.source_channel}, ref_channel={opt.ref_channel}, audio_channel={opt.audio_channel}")
        except Exception as e:
            logger.error(f"MODEL_004: Failed to create DINet model architecture: {str(e)}")
            raise

        try:
            self.dinet_model = torch.jit.load(opt.pretrained_clip_DINet_path)
            logger.debug(f"MODEL_005: DINet state dict loaded successfully")
        except Exception as e:
            logger.error(f"MODEL_009: Failed to load DINet state dict: {str(e)}")
            raise

        try:
            self.dinet_model.eval()
            logger.debug(f"MODEL_010: DINet model set to evaluation mode successfully")
        except Exception as e:
            logger.error(f"MODEL_011: Failed to set DINet model to eval mode: {str(e)}")
            raise
    #"""
    
    def data_preprocess_and_fine_tune(self, source_video_path: str, ft_epochs: int):
        """Prepare training data and train the model."""
        logger.debug(f"FT_001: Starting data preprocessing and fine_tuning - source_video_path={source_video_path}, ft_epochs={ft_epochs}")
        source_clip_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}'

        try:
            os.makedirs(source_clip_dir, exist_ok=True)
            logger.debug(f"FT_002: Source clip directory created: {source_clip_dir}")
        except Exception as e:
            logger.error(f"FT_003: Failed to create source clip directory {source_clip_dir}: {str(e)}")
            raise

        # Copy source video
        logger.debug(f"FT_004: Copying source video to {source_clip_dir}")
        # print("Copying source clips...")
        try:
            shutil.copy(source_video_path, source_clip_dir)
            #self._run_command(f"cp {source_video_path} {source_clip_dir}")
            logger.debug(f"FT_005: Source video copied successfully")
        except Exception as e:
            logger.error(f"FT_006: Failed to copy source video: {str(e)}")
            raise

        # Extract landmarks
        logger.debug(f"FT_007: Starting landmark extraction")
        # print("Running landmark extractor...")
        csv_path_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm'
        le_csv_path_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm'
        le_source_clip_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}'

        try:
            result_csv_paths = extract_and_save_face_landmarks_dir(source_clip_dir=le_source_clip_dir, csv_path_dir=le_csv_path_dir)
            logger.debug(f"FT_008: Landmark extraction completed - csv_path_dir={le_csv_path_dir}")
            #facial_landmarks_csv_filename = f"{self.project_id}.csv"
            #facial_landmarks_csv_path = os.path.join(self.output_dir, facial_landmarks_csv_filename)
            facial_landmarks_csv_path = os.path.normpath(os.path.join(os.getcwd(), f"./asserts/{self.project_id}.csv"))
            #os.path.join(self.output_dir, facial_landmarks_csv_filename)
            shutil.copy(result_csv_paths[0], facial_landmarks_csv_path)
            self.source_landmarks_csv = facial_landmarks_csv_path
        except Exception as e:
            logger.error(f"FT_009: Failed to extract landmarks: {str(e)}")
            raise

        # Data processing steps
        logger.debug(f"FT_010: Starting video frame extraction")
        # print("Extracting video frames...")
        video_frame_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_frame'
        try:
            extract_video_frame(source_video_dir=source_clip_dir, res_video_frame_dir=video_frame_dir)
            logger.debug(f"FT_011: Video frames extracted successfully - video_frame_dir={video_frame_dir}")
        except Exception as e:
            logger.error(f"FT_012: Failed to extract video frames: {str(e)}")
            raise

        logger.debug(f"FT_013: Starting audio extraction")
        # print("Extracting audio...")
        audio_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_audio'
        try:
            extract_audio(source_video_dir=source_clip_dir, res_audio_dir=audio_dir)
            logger.debug(f"FT_014: Audio extracted successfully - audio_dir={audio_dir}")
        except Exception as e:
            logger.error(f"FT_015: Failed to extract audio: {str(e)}")
            raise

        logger.debug(f"FT_016: Starting DeepSpeech feature extraction")
        # print("Extracting DeepSpeech features...")
        deepspeech_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_deepspeech'
        try:
            extract_deep_speech(audio_dir, deepspeech_dir, self.inference_opt.deepspeech_model_path, parallel=True, max_batch_size=4, max_workers=4)
            logger.debug(f"FT_017: DeepSpeech features extracted successfully - deepspeech_dir={deepspeech_dir}")
        except Exception as e:
            logger.error(f"FT_018: Failed to extract DeepSpeech features: {str(e)}")
            raise

        logger.debug(f"FT_019: Starting face cropping")
        # print("Cropping faces...")
        crop_face_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_crop_face'
        cf_csv_path_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm'
        try:
            crop_face_according_openfaceLM_parallel(openface_landmark_dir=cf_csv_path_dir,
                                        video_frame_dir=video_frame_dir, 
                                        res_crop_face_dir=crop_face_dir, clip_length=16,
                                        max_video_workers=4, max_clip_workers=2, max_frame_workers=4, progress_callback=None)
            logger.debug(f"FT_020: Face cropping completed successfully - crop_face_dir={crop_face_dir}")
        except Exception as e:
            logger.error(f"FT_021: Failed to crop faces: {str(e)}")
            raise

        #"""
        # Transfer augmentation data
        logger.debug(f"FT_022: Starting augmentation data transfer")
        # print("Transfer augmentation data...")
        augmentation_set = 'augmentation_set_very_small_processed'
        #augmentation_set = 'augmentation_set_small_processed'
        augmentation_set_crop_face_folders = f'./asserts/{augmentation_set}/split_video_25fps_crop_face/*'
        augmentation_set_deepspeech_files = f'./asserts/{augmentation_set}/split_video_25fps_deepspeech/*'
        try:
            #shutil.copytree(augmentation_set_crop_face_folders, crop_face_dir)
            self._run_command(f"cp -r {augmentation_set_crop_face_folders} {crop_face_dir}")
            logger.debug(f"FT_023: Augmentation crop face data copied successfully")
            #shutil.copytree(augmentation_set_deepspeech_files, deepspeech_dir)
            self._run_command(f"cp -r {augmentation_set_deepspeech_files} {deepspeech_dir}")
            logger.debug(f"FT_024: Augmentation deepspeech data copied successfully")
        except Exception as e:
            logger.error(f"FT_025: Failed to transfer augmentation data: {str(e)}")
            raise
        #"""

        # Generate training JSON
        logger.debug(f"FT_026: Generating training JSON")
        json_path = f'./asserts/training_data/jsons_ds/training_json_{self.project_id}.json'
        try:
            generate_training_json(crop_face_dir=crop_face_dir, deep_speech_dir=deepspeech_dir, clip_length=16, res_json_path=json_path)
            logger.debug(f"FT_027: Training JSON generated successfully - json_path={json_path}")
        except Exception as e:
            logger.error(f"FT_028: Failed to generate training JSON: {str(e)}")
            raise

        # Train model
        logger.debug(f"FT_029: Starting model training")
        try:
            ft_model_local_path = self._train_model(json_path, ft_epochs)
            logger.debug(f"FT_030: Model training completed - ft_model_local_path={ft_model_local_path}")
        except Exception as e:
            logger.error(f"FT_031: Failed to train model: {str(e)}")
            raise

    def _train_model(self, json_path: str, ft_epochs: int,  batch_size=7):
        #def _train_model(self, json_path: str, ft_epochs: int,  batch_size=4):
        #def _train_model(self, json_path: str, ft_epochs: int,  batch_size=2):
        """Train the DINet model."""
        logger.debug(f"TRAIN_001: Starting model training - json_path={json_path}, ft_epochs={ft_epochs}, batch_size={batch_size}")
        # print("Starting model training...")

        pretrained_syncnet_path = "/app/data/models/lipsync/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth"
        #pretrained_frame_dinet_path = "./asserts/training_model_weight/clip_training_256/netG_model_epoch_14_AMP_DS_Improved_AdaAT.pth"
        #pretrained_frame_dinet_path = "./asserts/training_model_weight/clip_training_256/netG_model_epoch_0_AMP_DS_Improved_AdaAT_LPIPS.pth"
        #pretrained_frame_dinet_path = "./asserts/training_model_weight/clip_training_256/netG_model_epoch_5_AMP_DS_LPIPS.pth"
        pretrained_frame_dinet_path = "/app/data/models/lipsync/netG_model_epoch_2_AMP_DS_LPIPS.pth"
        result_path = "./asserts/training_model_weight/clip_training_256"

        logger.debug(f"TRAIN_002: Training paths - syncnet={pretrained_syncnet_path}, dinet={pretrained_frame_dinet_path}, result={result_path}")

        try:
            os.environ["NCCL_DEBUG"] = "INFO"
            os.environ["NCCL_P2P_LEVEL"] = "NVL"
            os.environ["NCCL_IB_DISABLE"] = "1"
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
            logger.debug(f"TRAIN_003: Environment variables set for distributed training")
        except Exception as e:
            logger.error(f"TRAIN_004: Failed to set environment variables: {str(e)}")

        try:
            self.training_opt.batch_size = batch_size
            self.training_opt.train_data = json_path
            self.training_opt.focus_video_name = self.project_id

            self.training_opt.augment_num = 7000
            self.training_opt.mouth_region_size = 256
            self.training_opt.batch_size = batch_size
            self.training_opt.pretrained_syncnet_path = pretrained_syncnet_path
            self.training_opt.pretrained_frame_DINet_path = pretrained_frame_dinet_path
            self.training_opt.result_path = result_path
            self.training_opt.start_epoch = 0
            self.training_opt.end_epoch = 1
            self.training_opt.train_data = json_path
            self.training_opt.lr_g = 0.00005
            self.training_opt.lamb_perception = 10
            self.training_opt.lamb_syncnet_perception = 0.10
            logger.debug(f"TRAIN_005: Training options configured - batch_size={batch_size}, lr_g={self.training_opt.lr_g}")
        except Exception as e:
            logger.error(f"TRAIN_006: Failed to configure training options: {str(e)}")
            raise

        fine_tuned_DINet_path = f"./asserts/training_model_weight/clip_training_256/netG_model_epoch_{self.project_id}_source_ft.pth"
        logger.debug(f"TRAIN_007: Fine-tuned model will be saved to: {fine_tuned_DINet_path}")

        try:
            dinet_fine_tuning(self.training_opt, 200)
            logger.debug(f"TRAIN_008: fine_tuning completed successfully")
        except Exception as e:
            logger.error(f"TRAIN_009: fine_tuning failed: {str(e)}")
            raise

        return fine_tuned_DINet_path

    def remove_pre_post_silence(self, audio_path, top_db=20, frame_length=2048, hop_length=512):
        """
        Trim silence from audio using librosa.
        
        Parameters:
        -----------
        audio_path : str
            Path to the input audio file
        output_path : str, optional
            Path to save the trimmed audio
        top_db : float, default=20
            Threshold in dB below reference to consider as silence
            Higher values = more aggressive trimming. Typical range: 10-60
        frame_length : int, default=2048
            Number of samples per frame for analysis
        hop_length : int, default=512
            Number of samples between successive frames
        
        Returns:
        --------
        tuple or None
            (trimmed_audio, sample_rate) if output_path is None, otherwise None
        """
        # Load audio file
        audio, sr = librosa.load(audio_path, sr=None)
        
        # Trim silence
        trimmed_audio, index = librosa.effects.trim(
            audio,
            top_db=top_db,
            frame_length=frame_length,
            hop_length=hop_length
        )

        directory = os.path.dirname(audio_path)
        filename = os.path.basename(audio_path)[:-4]
        base_name = os.path.splitext(filename)[0]
        output_filename = f"{base_name}_pre_post_trimmed.wav"
        output_path = os.path.join(directory, output_filename)

        # Save or return
        if output_path:
            sf.write(output_path, trimmed_audio, sr)
            # print(f"Trimmed audio saved to {output_path}")
            # print(f"Original length: {len(audio)/sr:.2f}s, Trimmed length: {len(trimmed_audio)/sr:.2f}s")
            return trimmed_audio, sr, output_path
        else:
            return trimmed_audio, sr, output_path

    def convert_mp3_to_wav(self, mp3_path, wav_path):
        """
        Converts an MP3 file to WAV format using ffmpeg directly.
        Much faster than pydub.
        """
        if not os.path.exists(mp3_path):
            print(f"Error: File not found at {mp3_path}")
            return

        print(f"Starting conversion: {mp3_path} -> {wav_path}")
        
        try:
            # Direct ffmpeg conversion - very fast
            subprocess.run([
                'ffmpeg',
                '-v', 'quiet',
                '-i', mp3_path,           # Input file
                '-ar', '16000',           # Sample rate (optional, adjust as needed)
                '-ac', '1',               # Mono channel (optional)
                '-y',                     # Overwrite output file if exists
                '-loglevel', 'error',     # Only show errors
                wav_path                  # Output file
            ], check=True)
            
            print(f"Successfully converted to {wav_path}")
            
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg conversion failed: {e}")
        except Exception as e:
            print(f"An error occurred during conversion: {e}")

    """
    def convert_mp3_to_wav(self, mp3_path, wav_path):
        if not os.path.exists(mp3_path):
            print(f"Error: File not found at {mp3_path}")
            return

        print(f"Starting conversion: {mp3_path} -> {wav_path}")
        
        try:
            # 1. Load the MP3 file
            audio = AudioSegment.from_mp3(mp3_path)
            
            # 2. Export as WAV
            #    format="wav" tells pydub to encode as WAV
            audio.export(wav_path, format="wav")
            
            print(f"Successfully converted to {wav_path}")
            
        except Exception as e:
            print(f"An error occurred during conversion: {e}")
    """

    def generate_ds_feature(self, driving_audio_with_silence_path):
        #ds_feature_path = os.path.join(self.deepspeech_cache_dir, f"{audio_name}.npy")
        logger.debug(f"INF_020: Computing DeepSpeech features")
        # print("Computing DeepSpeech features......")

        try:
            ds_feature = self.ds_model.compute_audio_feature(driving_audio_with_silence_path)
            logger.debug(f"INF_021: DeepSpeech features computed - shape={ds_feature.shape}")
        except Exception as e:
            logger.error(f"INF_022: Failed to compute DeepSpeech features: {str(e)}")
            return None

        res_frame_length = ds_feature.shape[0]
        logger.debug(f"INF_023: Result frame length: {res_frame_length}")
        try:
            ds_feature_padding = np.pad(ds_feature, ((2, 2), (0, 0)), mode='edge')
            logger.debug(f"INF_024: DeepSpeech features padded - new_shape={ds_feature_padding.shape}")
        except Exception as e:
            logger.error(f"INF_025: Failed to pad DeepSpeech features: {str(e)}")
            return None

        return ds_feature_padding

    def process_lipsync_job(self, opt, source_video_path: str, driving_audio_info: Tuple[str, str, str]) -> Dict:
        """Process a single lipsync job."""
        start_time_job = time.time()
        answer_id, variation_id, driving_audio_path = driving_audio_info
        
        logger.debug(f"INF_001: Starting lipsync job - source_video={source_video_path}, answer_id={answer_id}, variation_id={variation_id}, driving_audio={driving_audio_path}")

        try:
            video_name = os.path.basename(source_video_path)[:-4]
            logger.debug(f"INF_002: Extracted video name: {video_name}")
        except Exception as e:
            logger.error(f"INF_003: Failed to extract video name from {source_video_path}: {str(e)}")
            return None
            
        if answer_id == "silent":
            audio_name = "silent"
        else:
            try:
                audio_name = os.path.basename(driving_audio_path)[:-4]
                logger.debug(f"INF_004: Extracted audio name: {audio_name}")
            except Exception as e:
                logger.error(f"INF_005: Failed to extract audio name from {driving_audio_path}: {str(e)}")
                return None

        job_output_dir = os.path.join(self.output_dir, f"{video_name}_{audio_name}")
        try:
            os.makedirs(job_output_dir, exist_ok=True)
            logger.debug(f"INF_006: Job output directory created: {job_output_dir}")
        except Exception as e:
            logger.error(f"INF_007: Failed to create job output directory {job_output_dir}: {str(e)}")
            return None

        ################ Deal with silent video case ####################
        if answer_id == "silent":
            logger.debug(f"INF_008: Processing silent video case")
            try:
                final_result = self._rename_and_cleanup({"final_video": source_video_path}, job_output_dir, answer_id, variation_id, video_name)
                shutil.rmtree(job_output_dir)
                logger.debug(f"INF_009: Silent video processed successfully in {time.time() - start_time_job:.2f} seconds")
                # print(f"Job finished in {time.time() - start_time_job:.2f} seconds.")
                return final_result
            except Exception as e:
                logger.error(f"INF_010: Failed to process silent video: {str(e)}")
                return None
        #################################################################
        
        with timer("Audio Processing (MP3 to WAV conversion)"):
            audio_directory = os.path.dirname(driving_audio_path)
            audio_filename = os.path.basename(driving_audio_path)[:-4]
            audio_base_name = os.path.splitext(audio_filename)[0]
            audio_output_filename = f"{audio_base_name}.wav"
            audio_output_wav_path = os.path.join(audio_directory, audio_output_filename)
            self.convert_mp3_to_wav(driving_audio_path, audio_output_wav_path)
            driving_audio_with_silence_path = audio_output_wav_path

        with timer("DeepSpeech Feature Generation"):
            pass  # Placeholder - actual DS feature generation happens in _run_forward_pass


        with timer("Loading Landmarks"):
            try:
                if not os.path.exists(self.source_landmarks_csv):
                    logger.error(f"INF_028: Landmarks file not found: {self.source_landmarks_csv}")
                    raise FileNotFoundError(f"Landmarks file not found: {self.source_landmarks_csv}")
                    
                video_landmark_data = load_landmark_openface(self.source_landmarks_csv).astype(int)
                logger.debug(f"INF_029: Landmarks loaded successfully - shape={video_landmark_data.shape}")
            except Exception as e:
                logger.error(f"INF_030: Failed to load landmarks: {str(e)}")
                return None

        # Run inference
        logger.debug(f"INF_040: Starting batch inference")
        #try:
        with timer("Forward Pass (DINet Inference)"):
            raw_av_data_paths = self._run_forward_pass(
                opt, source_video_path, 
                video_landmark_data,
                job_output_dir, driving_audio_with_silence_path, answer_id
            )
            logger.debug(f"INF_041: Batch inference completed successfully")
        #except Exception as e:
        #    logger.error(f"INF_042: Failed during batch inference: {str(e)}")
        #    return None

        try:
            shutil.rmtree(job_output_dir)
            logger.debug(f"INF_046: Job output directory cleaned up: {job_output_dir}")
        except Exception as e:
            logger.error(f"INF_047: Failed to clean up job output directory: {str(e)}")

        job_duration = time.time() - start_time_job
        logger.info(f"Lipsync Job COMPLETED in {job_duration:.2f}s ({job_duration/60:.2f}m)")

        return raw_av_data_paths

    def _extract_frames_from_video(self, video_path: str, save_dir: str) -> Tuple[int, int]:
        """Extract frames from video and return video dimensions."""
        logger.debug(f"VIDEO_001: Extracting frames from video - video_path={video_path}, save_dir={save_dir}")

        try:
            video_capture = cv2.VideoCapture(video_path)
            if not video_capture.isOpened():
                logger.error(f"VIDEO_002: Failed to open video file: {video_path}")
                raise ValueError(f"Failed to open video file: {video_path}")            
            logger.debug(f"VIDEO_003: Video opened successfully")
        except Exception as e:
            logger.error(f"VIDEO_004: Error opening video file {video_path}: {str(e)}")
            raise

        try:
            fps = video_capture.get(cv2.CAP_PROP_FPS)
            frames = video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
            frame_height = video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            frame_width = video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            
            logger.debug(f"VIDEO_005: Video properties - fps={fps}, frames={frames}, size=({frame_width}x{frame_height})")
            
            if int(fps) != 25:
                logger.debug(f'VIDEO_006: Warning - input video {os.path.basename(video_path)} is not 25 fps, actual fps={fps}')
                # print(f'Warning: the input video {os.path.basename(video_path)} is not 25 fps.')
        except Exception as e:
            logger.error(f"VIDEO_007: Failed to get video properties: {str(e)}")
            video_capture.release()
            raise
        
        try:
            for i in range(int(frames)):
                ret, frame = video_capture.read()
                if not ret:
                    logger.debug(f"VIDEO_008: Finished reading frames at frame {i}/{int(frames)}")
                    break
                result_path = os.path.join(save_dir, str(i).zfill(6) + '.jpg')
                cv2.imwrite(result_path, frame)
            
            logger.debug(f"VIDEO_009: Successfully extracted {i} frames to {save_dir}")
        except Exception as e:
            logger.error(f"VIDEO_010: Error extracting frames: {str(e)}")
            raise
        finally:
            video_capture.release()
            logger.debug(f"VIDEO_011: Video capture released")
        
        return (int(frame_width), int(frame_height))

    def _get_cuda_tensor_frames(self, cuda_decoder):
        num_frames = cuda_decoder.metadata.num_frames_from_content
        return num_frames, [cuda_decoder.get_frames_at([index]).data.to(torch.float32) for index in range(num_frames)]

    async def wav_extract_from_driving_audio(self, driving_audio_path, batched_audio_frames, audio_frames, chunk_duration_ms=1000):
        """Example of how to use the function."""
        num_chunks = await split_audio_to_chunks(driving_audio_path, batched_audio_frames, audio_frames, chunk_duration_ms=chunk_duration_ms)

        print(f"Created {num_chunks} chunks")
        print(f"Each chunk size: {len(batched_audio_frames[0])} bytes")

        # Concatenate all chunks back into a single file for sanity check
        #concatenate_chunks(chunks, 'output_concatenated.wav')
        
        # Optional: Save first chunk to verify individual chunk
        #with open('test_chunk.wav', 'wb') as f:
        #    f.write(chunks[0])

    def _generate_deepspeech_for_audio_window(self, audio_window):
        audio_data = []
        for chunk_bytes in audio_window:
            sr, audio_chunk_numpy = self.wav_bytes_to_numpy(chunk_bytes)
            audio_data.append(audio_chunk_numpy.astype(np.float32))

        # Concatenate into single audio array: shape will be (3200,) for 5 chunks
        concatenated_audio = np.concatenate(audio_data)

        # NOW get DeepSpeech features from the concatenated audio
        features = ds_model._audio_to_features(concatenated_audio)
        return ds_model._single_audio_inference(features)

    def precompute_masks_gpu(self, all_moving_average_landmarks, video_size, mask_type="full_face"):
        """Pre-compute all masks on GPU once."""
        logger.debug(f"MASK_GPU_001: Pre-computing {len(all_moving_average_landmarks)} masks on GPU")
        masks_gpu = []
        
        for moving_avg_landmark in all_moving_average_landmarks:
            frame_landmark = np.round(moving_avg_landmark[0, :, :], decimals=0).astype(int)
            mask_landmarks, _ = self._get_mask_landmarks(frame_landmark, mask_type, padding_pixels=-5)
            
            # Create mask on CPU first (OpenCV doesn't support GPU convex hull directly in python bindings easily)
            # We could optimize this further but doing it once per video is fast enough
            mask = np.zeros(video_size[::-1] + (3,), dtype=bool)
            hull = cv2.convexHull(mask_landmarks)
            roi = np.zeros(video_size[::-1], dtype=np.uint8)
            cv2.fillConvexPoly(roi, hull, 255)
            
            # Convert to boolean mask where ROI is 255
            # We want the mask to be True where we want to KEEP the lipsynced face
            # In the original code: mask = roi_lipsynced == 0 (which is the background)
            # final_frame[mask] = lipsynced_frame[mask] -> this seems wrong in original logic description but let's follow:
            # Original: 
            # hull_lipsynced = cv2.convexHull(mask_landmarks)
            # roi_lipsynced = np.copy(lipsynced_frame)
            # cv2.fillConvexPoly(roi_lipsynced, hull_lipsynced, (0, 0, 0)) -> roi_lipsynced has BLACK hole where face is
            # mask = roi_lipsynced == 0 -> mask is TRUE where face is (and potentially other black pixels?)
            # final_frame[mask] = lipsynced_frame[mask] -> copy lipsynced face into final frame
            
            # So we want a mask that is TRUE where the face is.
            mask_bool = roi == 255
            
            # Transfer to GPU as Torch Tensor
            masks_gpu.append(torch.from_numpy(mask_bool).cuda())
        
        return masks_gpu

    def precompute_all_deepspeech_features(self, batched_audio_frames, ds_model):
        """Pre-compute ALL DeepSpeech features before the loop."""
        logger.debug(f"DS_GPU_001: Pre-computing DeepSpeech features for {len(batched_audio_frames)} chunks")
        all_features = []
        
        # Process in batches
        # Note: ds_model.compute_batch_features needs to be implemented or we loop
        # Assuming we loop for now as DeepSpeech model might not have batch method exposed easily
        # or we use the existing compute_audio_chunk_feature
        
        for audio_window in batched_audio_frames:
            # audio_window is list of bytes
            ds_feature = self.ds_model.compute_audio_chunk_feature(audio_window)
            all_features.append(ds_feature)
        
        # Pad all features
        padded_features = [
            np.pad(feat, ((2, 2), (0, 0)), mode='edge') 
            for feat in all_features
        ]
        return padded_features

    def _run_forward_pass(self, opt, source_video_path, res_video_landmark_data_pad,
                        job_output_dir, driving_audio_path, answer_id) -> Dict[str, str]:
        """Run the batch inference process with Tier 1 optimizations."""
        logger.info(f"\n{'='*60}\nStarting Forward Pass\n{'='*60}")
        
        video_answer_id_dir = os.path.join(self.video_frame_dir, answer_id)
        os.makedirs(video_answer_id_dir, exist_ok=True)

        resize_w = int(opt.mouth_region_size + opt.mouth_region_size // 4)            # 320
        resize_h = int((opt.mouth_region_size // 2) * 3 + opt.mouth_region_size // 8) # 416

        logger.debug(f"FORWARD_PASS_002: Batch parameters - resize=({resize_w}x{resize_h})")

        # Pre-calculate smoothed landmarks
        logger.debug(f"FORWARD_PASS_006: Pre-calculating smoothed landmarks")
        beta = 0.25
        all_moving_average_landmarks = []
        moving_average_landmark = None

        # Get video info first
        with timer("Video Decoder Initialization"):
            cuda_decoder = VideoDecoder(source_video_path, device="cuda")
            num_video_frames = cuda_decoder.metadata.num_frames_from_content
            first_frame = cuda_decoder.get_frames_at([0]).data
            video_size = (first_frame.shape[3], first_frame.shape[2]) # C, H, W -> W, H

        with timer("Landmark Smoothing (Moving Average)"):
            for clip_end_index in range(5, num_video_frames + 5):
                landmark_seq = np.expand_dims(res_video_landmark_data_pad[clip_end_index - 5, :, :], axis=0)
                if moving_average_landmark is None:
                    moving_average_landmark = landmark_seq
                else:
                    moving_average_landmark = beta * moving_average_landmark + (1 - beta) * landmark_seq
                all_moving_average_landmarks.append(moving_average_landmark)            
        
        # [OPTIMIZATION] Pre-compute masks on GPU - DISABLED: Using CPU-based OpenCV masking instead
        # with timer("Mask Pre-computation on GPU"):
        #     precomputed_masks_gpu = self.precompute_masks_gpu(all_moving_average_landmarks, video_size, "full_face")

        # Audio processing
        batched_audio_frames = []
        audio_frames = []
        CHUNK_DURATION_MS = 2000
        
        with timer("Audio Extraction from Driving Audio"):
            asyncio.run(self.wav_extract_from_driving_audio(driving_audio_path, batched_audio_frames, audio_frames, chunk_duration_ms=CHUNK_DURATION_MS))
        
        # [OPTIMIZATION] Pre-compute DeepSpeech features
        with timer("DeepSpeech Feature Pre-computation"):
            all_padded_ds_features = self.precompute_all_deepspeech_features(batched_audio_frames, self.ds_model)
        
        num_audio_frames = len(audio_frames)
        ds_sequence_length = CHUNK_DURATION_MS // 40

        num_audio_frames = len(audio_frames)
        ds_sequence_length = CHUNK_DURATION_MS // 40

        # video_frames = [] # REMOVED: Streaming directly
        BATCH_SIZE = 1 # TorchScript model was traced with batch_size=1
        
        # Initialize NATS Streamer
        nats_streamer = NatsStreamer()
        nats_streamer.start()
        
        # Publish START message
        job_id = f"{self.project_id}_{answer_id}"
        start_payload = json.dumps({
            "type": "start",
            "job_id": job_id,
            "fps": 25,
            "width": video_size[0],
            "height": video_size[1],
            "audio_path": driving_audio_path, # Consumer can load this
            "total_frames": num_audio_frames
        }).encode()
        nats_streamer.publish(f"lipsync.job.{job_id}", start_payload)
        logger.info(f"NATS: Published START for job {job_id}")

        # Frame cache to avoid re-decoding same frame multiple times within short window
        frame_cache = {} 
        
        logger.info(f"FORWARD_PASS_010: Starting optimized batch processing with BATCH_SIZE={BATCH_SIZE}")
        logger.info(f"  - Total frames to process: {num_audio_frames}")
        logger.info(f"  - Video size: {video_size}")

        with timer(f"Batch Inference (Processing {num_audio_frames} frames)"):
            start_time = time.time()
            
            for i in range(5, num_audio_frames + 5, BATCH_SIZE):
                batch_end = min(i + BATCH_SIZE, num_audio_frames + 5)
                
                # Lists to hold batch tensors
                batch_source_tensor = []
                batch_ref_tensor = []
                batch_ds_tensor = []
                batch_indices = range(i, batch_end)
                
                # Prepare batch
                for idx in batch_indices:
                    clip_end_index = idx
                    if idx > num_audio_frames:
                        idx = num_audio_frames # Clamp for safety
                    
                    # 1. Get Frame (Source & Ref are same base frame)
                    frame_idx = clip_end_index - 5
                    if frame_idx in frame_cache:
                        base_frame = frame_cache[frame_idx]
                    else:
                        base_frame = cuda_decoder.get_frames_at([frame_idx]).data # [1, 3, H, W]
                        frame_cache[frame_idx] = base_frame
                        # Cleanup cache
                        if len(frame_cache) > 20:
                            min_k = min(frame_cache.keys())
                            del frame_cache[min_k]

                    # 2. Process Reference
                    current_moving_landmark = all_moving_average_landmarks[frame_idx]
                    _, crop_radius = compute_crop_radius(video_size, current_moving_landmark, random_scale=1)
                    crop_radius_1_4 = crop_radius // 4
                    
                    ref_img_crop = base_frame / 255.0
                    ref_landmark = res_video_landmark_data_pad[frame_idx, :, :]
                    
                    # Crop
                    ref_img_crop = ref_img_crop[:, :,
                        ref_landmark[29, 1] - crop_radius:ref_landmark[29, 1] + crop_radius * 2 + crop_radius_1_4,
                        ref_landmark[33, 0] - crop_radius - crop_radius_1_4:ref_landmark[33, 0] + crop_radius + crop_radius_1_4
                    ]
                    # Resize
                    ref_img_crop = F.interpolate(ref_img_crop, size=(resize_h, resize_w), mode='bilinear', align_corners=False)
                    
                    # Ref tensor is 5 copies of this (dim 1)
                    ref_tensor = torch.cat([ref_img_crop] * 5, dim=1)
                    batch_ref_tensor.append(ref_tensor)
                    
                    # 3. Process Source
                    source_input = ref_img_crop.clone() 
                    
                    # Apply mask to source input (mouth region zeroed out)
                    source_input[:, :,
                                opt.mouth_region_size//2:opt.mouth_region_size//2 + opt.mouth_region_size,
                                opt.mouth_region_size//8:opt.mouth_region_size//8 + opt.mouth_region_size] = 0
                    
                    batch_source_tensor.append(source_input)
                    
                    # 4. Process Audio
                    ds_index = (clip_end_index - 5) // ds_sequence_length
                    ds_feature_index = (clip_end_index - 5) % ds_sequence_length
                    
                    ds_feat = all_padded_ds_features[ds_index][ds_feature_index:ds_feature_index + 5]
                    ds_tensor = torch.from_numpy(ds_feat).permute(1, 0).unsqueeze(0).float().cuda()
                    batch_ds_tensor.append(ds_tensor)

                # Stack batches
                if not batch_source_tensor:
                    continue
                    
                real_batch_source = torch.cat(batch_source_tensor, dim=0) # [B, 3, H, W]
                real_batch_ref = torch.cat(batch_ref_tensor, dim=0)       # [B, 15, H, W]
                real_batch_ds = torch.cat(batch_ds_tensor, dim=0)         # [B, 29, 5]
                
                # Inference
                with torch.no_grad():
                    with autocast('cuda'):
                        output_batch = self.dinet_model(real_batch_source, real_batch_ref, real_batch_ds)
                
                # Post-process batch
                for k, idx in enumerate(batch_indices):
                    pre_frame_tensor = output_batch[k:k+1] # Keep dim [1, 3, H, W]
                    
                    # GPU Post-processing - Convert to CPU for masking
                    frame_idx = idx - 5
                    current_moving_landmark = all_moving_average_landmarks[frame_idx]
                    _, crop_radius = compute_crop_radius(video_size, current_moving_landmark, random_scale=1)
                    crop_radius_1_4 = crop_radius // 4
                    frame_landmark = np.round(current_moving_landmark[0, :, :], decimals=0).astype(int)
                    
                    y_start = frame_landmark[29, 1] - crop_radius
                    x_start = frame_landmark[33, 0] - crop_radius - crop_radius_1_4
                    y_end = frame_landmark[29, 1] + crop_radius * 2 + crop_radius_1_4
                    x_end = frame_landmark[33, 0] + crop_radius + crop_radius_1_4
                    crop_h, crop_w = y_end - y_start, x_end - x_start
                    
                    # Convert to CPU numpy for OpenCV processing
                    pre_frame_cpu = pre_frame_tensor.float().squeeze(0).permute(1, 2, 0).detach().cpu().numpy() * 255
                    pre_frame_resize = cv2.resize(pre_frame_cpu, (crop_w, crop_h))
                    
                    source_img = frame_cache[frame_idx].squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
                    lipsynced_frame = np.copy(source_img)
                    
                    # Paste the lip-synced region
                    lipsynced_frame[y_start: frame_landmark[29, 1] + crop_radius * 2, 
                        x_start: x_end, :] = pre_frame_resize[:crop_radius * 3, :, :]
                    
                    # Apply mask using OpenCV (like lipsync_pipeline_optimized.py)
                    mask_landmarks, top_middle = self._get_mask_landmarks(
                        frame_landmark, "full_face", padding_pixels=-5
                    )
                    
                    hull_lipsynced = cv2.convexHull(mask_landmarks)
                    roi_lipsynced = np.copy(lipsynced_frame)
                    cv2.fillConvexPoly(roi_lipsynced, hull_lipsynced, (0, 0, 0))
                    
                    final_frame = np.copy(source_img)
                    mask = roi_lipsynced == 0
                    final_frame[mask] = lipsynced_frame[mask]
                    
                    # Ensure uint8
                    final_frame = final_frame.astype(np.uint8)
                    
                    # Compress to JPEG
                    ret, jpeg_buffer = cv2.imencode('.jpg', final_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ret:
                        # Create header with frame index
                        header = json.dumps({
                            "type": "frame",
                            "frame_idx": len(batch_indices) * 0 + k + i - 5, # Calculate global index
                            "job_id": job_id
                        }).encode()
                        
                        # Payload: 4 bytes header length + header + jpeg bytes
                        # Actually simpler: Just send raw JPEG and put metadata in NATS headers if using JS
                        # But for core NATS, let's just send a JSON envelope with base64
                        # Or even better/faster: Binary format -> [4 bytes index][jpeg bytes]
                        
                        # Let's use a simple JSON envelope for compatibility and ease of debugging
                        # payload = json.dumps({
                        #     "type": "frame",
                        #     "index": i + k,
                        #     "data": base64.b64encode(jpeg_buffer).decode('utf-8')
                        # }).encode()
                        
                        # OPTIMIZED BINARY PAYLOAD:
                        # [4 bytes: frame_index (big endian)] + [JPEG bytes]
                        frame_index = i + k - 5
                        index_bytes = frame_index.to_bytes(4, byteorder='big')
                        payload = index_bytes + jpeg_buffer.tobytes()
                        
                        nats_streamer.publish(f"lipsync.job.{job_id}.frames", payload)
                        
                        if frame_index % 50 == 0:
                            logger.info(f"NATS: Published frame {frame_index}")
                        
                    # video_frames.append(final_frame)

            # Calculate FPS for this batch
            end_time = time.time()
            # num_frames = len(video_frames)
            num_frames = len(batch_indices) # Approximate for logging
            # processing_fps = num_frames / (end_time - start_time) if (end_time - start_time) > 0 else 0
            # logger.info(f"  Processing FPS: {processing_fps:.2f} | Frames processed: {num_frames}/{num_audio_frames}")

        # Publish END message
        end_payload = json.dumps({
            "type": "end",
            "job_id": job_id
        }).encode()
        nats_streamer.publish(f"lipsync.job.{job_id}", end_payload)
        logger.info(f"NATS: Published END for job {job_id}")
        
        # Give NATS a moment to flush
        # time.sleep(1.0) # Replaced with explicit flush
        nats_streamer.flush()
        nats_streamer.close()

        # TEMPORARY: Skip video writing to measure pure inference time
        with timer("Video Writing (FFmpeg)"):
             logger.info("Video writing delegated to NATS consumer.")
             inference_result_path = "streamed_via_nats"
        
        return {}

    def write_video_audio_raw_data(self, video_frames, audio_frames, answer_id):
        #raw_av_data_paths = self.write_video_audio_raw_data(video_frames, audio_frames, answer_id)
        raw_av_data_paths = {}
        video_frames[-1] = video_frames[-2]

        num_video_frames = len(video_frames)
        num_audio_frames = len(audio_frames)

        if num_audio_frames != num_video_frames:
            logger.info(f"FORWARD_PASS_019: Warning: Mismatch! Video has {num_video_frames} frames, but audio has {num_audio_frames} chunks.")
            # print(f"Warning: Mismatch! Video has {num_video_frames} frames, but audio has {num_audio_frames} chunks.")
            # print("Processing the smaller number of items.")

        total_items = min(num_audio_frames, num_video_frames)
        # print(f"Writing {total_items} individual video and audio files...")

        # --- 4. Loop and Write Each File ---
        for i in range(total_items):
            # Get the data for this iteration
            frame = video_frames[i]
            audio_chunk = audio_frames[i]

            # --- Define file paths with zero-padding (e.g., frame_00001.raw) ---
            # Using 5 digits of padding (:05d) supports up to 99,999 frames

            video_answer_id_dir = os.path.join(self.video_frame_dir, answer_id)
            audio_answer_id_dir = os.path.join(self.audio_frame_dir, answer_id)

            os.makedirs(video_answer_id_dir, exist_ok=True)
            os.makedirs(audio_answer_id_dir, exist_ok=True)

            video_filepath = os.path.join(video_answer_id_dir, f"{i:05d}.raw")
            audio_filepath = os.path.join(audio_answer_id_dir, f"{i:05d}.pcm")

            # --- Write the single video frame ---
            # Writing a numpy array of dtype uint8 (0 - 255).
            # Written as raw bytes file.
            try:
                with open(video_filepath, 'wb') as f_vid:
                    f_vid.write(frame.tobytes())
            except Exception as e:
                # print(f"Error writing video frame {i}: {e}")
                break # Stop if we hit an error

            # --- Write the single audio chunk (with conversion) ---
            try:
                # Convert from float32 (range -1.0 to 1.0) to int16
                scaled_chunk = (audio_chunk * 32767).astype(np.int16)
                
                with open(audio_filepath, 'wb') as f_aud:
                    f_aud.write(scaled_chunk.tobytes())
            except Exception as e:
                # print(f"Error writing audio chunk {i}: {e}")
                break # Stop if we hit an error

            raw_av_data_paths[i] = (video_filepath, audio_filepath)

            if (i + 1) % 100 == 0:
                logger.info(f"FORWARD_PASS_019: Processed {i + 1} / {total_items} files...")
                # print(f"Processed {i + 1} / {total_items} files...")

            # print(f"\nAll done. Files saved in '{self.video_frame_dir}' and '{self.audio_frame_dir}'.")
        return raw_av_data_paths

    def _apply_directional_padding_from_centroid(self, landmarks, padding_pixels):
        """
        Apply directional padding to landmarks based on their angle from the landmarks' centroid.
        """
        logger.debug(f"LANDMARK_001: Applying directional padding - padding_pixels={padding_pixels}, landmark_count={len(landmarks)}")
        
        try:
            # Calculate the centroid (center) of the landmarks
            centroid_x = np.mean(landmarks[:, 0])
            centroid_y = np.mean(landmarks[:, 1])
            logger.debug(f"LANDMARK_002: Centroid calculated - ({centroid_x}, {centroid_y})")
        except Exception as e:
            logger.error(f"LANDMARK_003: Failed to calculate centroid: {str(e)}")
            raise

        padded_landmarks = []

        try:
            for landmark in landmarks:
                x, y = landmark[0], landmark[1]

                # Calculate vector from centroid to landmark
                dx = x - centroid_x
                dy = y - centroid_y

                # Calculate distance and normalize the direction vector
                distance = np.sqrt(dx**2 + dy**2)

                if distance > 0:
                    # Normalize direction vector
                    norm_dx = dx / distance
                    norm_dy = dy / distance

                    # Apply padding in the direction away from centroid
                    padded_x = x + norm_dx * padding_pixels
                    padded_y = y + norm_dy * padding_pixels

                    # Ensure coordinates remain as integers
                    padded_landmarks.append([int(np.round(padded_x)), int(np.round(padded_y))])
                else:
                    # If landmark is at centroid, keep original position
                    padded_landmarks.append([int(x), int(y)])
            
            logger.debug(f"LANDMARK_004: Directional padding applied successfully")
            return np.array(padded_landmarks)
        except Exception as e:
            logger.error(f"LANDMARK_005: Failed to apply directional padding: {str(e)}")
            raise

    def _get_mask_landmarks(self, frame_landmark, mask_type, padding_pixels=5):
        """Get mask landmarks based on mask type with optional directional padding."""
        logger.debug(f"MASK_001: Getting mask landmarks - mask_type={mask_type}, padding_pixels={padding_pixels}")
        
        try:
            if mask_type == 'lower_half':
                mask_landmarks = np.array([frame_landmark[2], frame_landmark[14], frame_landmark[8]])
                top_middle = None
                logger.debug(f"MASK_002: Lower half mask created")
                
            elif mask_type == 'full_face':
                # Original mask landmarks (face perimeter)
                mask_landmarks = np.concatenate((frame_landmark[17:20], frame_landmark[0:16]), 0)
                mask_landmarks = np.concatenate((mask_landmarks, frame_landmark[26:23:-1]), 0)
                
                # Apply directional padding based on landmark centroid
                if padding_pixels > 0:
                    mask_landmarks = self._apply_directional_padding_from_centroid(
                        mask_landmarks, padding_pixels
                    )
                    logger.debug(f"MASK_003: Full face mask created with padding")
                else:
                    logger.debug(f"MASK_004: Full face mask created without padding")
            
                top_middle = None
                
            else:
                # Default case
                mask_landmarks = np.array([frame_landmark[2], frame_landmark[14], frame_landmark[8]])
                top_middle = None
                logger.debug(f"MASK_005: Default mask created")
            
            return mask_landmarks, top_middle
        except Exception as e:
            logger.error(f"MASK_006: Failed to create mask landmarks: {str(e)}")
            raise

    def _rename_and_cleanup(self, result_videos: Dict[str, str], job_output_dir: str, 
                          answer_id: str, variation_id: str, video_name: str) -> Dict:
        """Rename and cleanup temporary files."""
        logger.debug(f"RENAME_AND_CLEANUP_001: Starting upload and cleanup - answer_id={answer_id}, variation_id={variation_id}, video_name={video_name}")
        original_video_path = result_videos["final_video"]
        try:
            if variation_id:
                base_filename = f"{video_name}_lipsynced_with_{answer_id}_{variation_id}"
            else:
                base_filename = f"{video_name}_lipsynced_with_{answer_id}"
            bg_video_name = f"{self.project_id}_{base_filename}_bg.mp4"            
            logger.debug(f"RENAME_AND_CLEANUP_005: Generated output filenames - bg={bg_video_name}")
        except Exception as e:
            logger.error(f"RENAME_AND_CLEANUP_006: Failed to generate output filenames: {str(e)}")
            return None

        # Move files to output directory
        local_bg_video_path = os.path.join(self.output_dir, bg_video_name)

        # Special case of genie animation
        if "welcome" in answer_id:
            logger.debug(f"RENAME_AND_CLEANUP_007: Processing welcome video with genie animation")
            
            try:
                welcome_bg_video_name = f"{self.project_id}_{base_filename}_bg_welcome.mp4"
                welcome_local_bg_video_path = os.path.join(self.output_dir, welcome_bg_video_name)

                apply_genie_animation(original_video_path, welcome_local_bg_video_path)
                logger.debug(f"RENAME_AND_CLEANUP_008: Genie animation applied to bg video")

                shutil.move(welcome_local_bg_video_path, local_bg_video_path)
                logger.debug(f"RENAME_AND_CLEANUP_012: Welcome videos moved to final locations")
            except Exception as e:
                logger.error(f"RENAME_AND_CLEANUP_013: Failed to process welcome video with genie animation: {str(e)}")
                return None
        else:
            logger.debug(f"RENAME_AND_CLEANUP_014: Processing standard video without genie animation")
            
            try:
                shutil.move(original_video_path, local_bg_video_path)
                logger.debug(f"RENAME_AND_CLEANUP_015: Videos moved to output directory")
            except Exception as e:
                logger.error(f"RENAME_AND_CLEANUP_017: Failed to move videos: {str(e)}")
                return None

        result = {
            "video_with_background": local_bg_video_path,
        }
        return result

    def setup_intermediate_project_directories(self):
        # Initialize paths
        self.local_data_dir = f"./asserts/{self.project_id}_local_data"
        self.output_dir = f'./asserts/{self.project_id}_inference_result'
        self.segments_landmark_dir = f'./asserts/training_data/segment_landmarks_{self.project_id}'
        self.landmark_cache_dir = os.path.join(self.output_dir, 'landmark_cache')
        self.deepspeech_cache_dir = os.path.join(self.output_dir, 'deepspeech_cache')

        self.video_frame_dir = os.path.join(self.output_dir, 'video_frames')
        self.audio_frame_dir = os.path.join(self.output_dir, 'audio_frames')

        logger.debug(f"INIT_006: Directory paths initialized - local_data_dir={self.local_data_dir}, output_dir={self.output_dir}")
        self.inference_opt.output_dir = self.output_dir
        # Setup directories
        try:
            self._setup_directories()
            logger.debug(f"INIT_007: Directories setup completed successfully")
        except Exception as e:
            logger.error(f"INIT_008: Failed to setup directories: {str(e)}")

    def run_fine_tuning(self, request: dict) -> Dict:
        """Run the lipsync fine_tuning pipeline."""
        logger.debug(f"PIPELINE_000_1: Starting fine_tuning pipeline - deleting intermediate files.....")

        ft_project_id = request.get("project_id", None)
        if not ft_project_id:
            logger.error(f"PIPELINE_000_4: project_id missing in request")
            return None
        else:
            self.project_id = ft_project_id

        self.setup_intermediate_project_directories()
        #self._setup_directories()
        #self.ds_model.__del__()
        #self.ds_model = None
        logger.debug(f"PIPELINE_000_2: Directories setup completed successfully")        

        ft_epochs = 1
        source_video_path = f"{self.local_data_dir}/{self.project_id}.mp4"
        shutil.copy(request.get("source_video_path", None), source_video_path)

        logger.debug(f"PIPELINE_001: Starting fine_tuning pipeline - source_video={source_video_path}, ft_epochs={ft_epochs}")
        start_time = time.time()

        logger.debug(f"PIPELINE_010: Getting fine-tuned checkpoint")

        try:
            ft_local_path = self.get_fine_tuned_checkpoint(source_video_path, inference_mode_only=False, force_fine_tuning=True)
            logger.debug(f"PIPELINE_011: Fine-tuned checkpoint obtained - local={ft_local_path}")
        except Exception as e:
            logger.error(f"PIPELINE_012: Failed to get fine-tuned checkpoint: {str(e)}")
            return None

        try:
            torch.cuda.empty_cache()
            logger.debug(f"PIPELINE_019: CUDA cache cleared")
        except Exception as e:
            logger.error(f"PIPELINE_020: Failed to clear CUDA cache: {str(e)}")

        logger.debug(f"PIPELINE_021: fine_tuning pipeline completed in {time.time() - start_time:.2f} seconds")
        #self.ds_model = DeepSpeech(self.inference_opt.deepspeech_model_path)
        self.delete_all_intermediate_files()
        return {
            "project_id": self.project_id,
            "checkpoint_local_path": ft_local_path,
            "path_to_csv": self.source_landmarks_csv
        }

    def ping_backend_endpoint(self, ft_gcs_path):
        """Ping backend endpoint with fine-tuned model path."""
        logger.debug(f"API_001: Pinging backend endpoint - project_id={self.project_id}, ft_gcs_path={ft_gcs_path}")
        
        url = f'https://fi.development.flamapis.com/flamflix-creation-svc/api/v1/projects/{self.project_id}'

        headers = {
            'Content-Type': 'application/json',
            'x-api-key': self.backend_api_token
        }

        data = {
            'avatar_url': ft_gcs_path
        }

        try:
            response = requests.put(url, json=data, headers=headers)
            response.raise_for_status()
            logger.debug(f"API_002: Backend endpoint pinged successfully - status_code={response.status_code}")
            # print("Success!")
            # print(response.json())
        except requests.exceptions.HTTPError as e:
            logger.error(f"API_003: HTTP error pinging backend - status_code={response.status_code}, error={str(e)}")
            # print(f"Error: {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"API_004: Request error pinging backend: {str(e)}")
            # print(f"Error: {e}")

    def get_fine_tuned_checkpoint(self, source_video_path, inference_mode_only=False, force_fine_tuning=False):
        """Create fine-tuned checkpoint."""
        logger.debug(f"CHECKPOINT_001: Getting fine-tuned checkpoint - source_video={source_video_path}, inference_only={inference_mode_only}, force_ft={force_fine_tuning}")
        checkpoint_result_path = os.path.normpath(os.path.join(os.getcwd(), f"./asserts/training_model_weight/clip_training_256"))
        ft_pth_basename = 'netG_model_epoch_{}_source_ft.pt'.format(self.project_id)
        ft_local_path = os.path.join(checkpoint_result_path, ft_pth_basename)
        self.data_preprocess_and_fine_tune(source_video_path, 1)
        return ft_local_path

    def fetch_content_context(self, project_id: str, backend_api_token: str) -> Dict:
        """Fetch project data from the Flamflix Creation Service API."""
        logger.debug(f"API_005: Fetching content context - project_id={project_id}")
        
        url = f"https://fi.development.flamapis.com/flamflix-creation-svc/api/v1/projects/{project_id}"
        headers = {
            'Content-Type': 'application/json',
            'x-api-key': self.backend_api_token
        }
        
        try:
            logger.debug(f"API_006: Sending GET request to {url}")
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            logger.debug(f"API_007: Successfully fetched content context for project_id={project_id}")
            
            return result
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"API_008: HTTP error fetching content context - project_id={project_id}, status_code={response.status_code}, response={response.text}")
            raise
        except requests.exceptions.ConnectionError as e:
            logger.error(f"API_009: Connection error fetching content context - project_id={project_id}: {str(e)}")
            raise
        except requests.exceptions.Timeout as e:
            logger.error(f"API_010: Timeout fetching content context - project_id={project_id}: {str(e)}")
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f"API_011: Request failed for project_id={project_id}: {str(e)}")
            raise
        except ValueError as e:
            logger.error(f"API_012: Failed to parse JSON for project_id={project_id}: {str(e)}")
            raise

    def run_optimized_inference(self, request):
        """Run optimized inference pipeline."""
        logger.info(f"\n{'='*80}\nLIPSYNC PIPELINE STARTED\n{'='*80}\n")
        self.generation_start_time = time.time()
        max_retries = 50

        ft_project_id = request.get("project_id", None)
        if not ft_project_id:
            logger.error(f"PIPELINE_000_4: project_id missing in request")
            return None
        else:
            self.project_id = ft_project_id
            logger.info(f"Project ID: {self.project_id}")

        with timer("Directory Setup"):
            self.setup_intermediate_project_directories()

        logger.debug(f"INFERENCE_020: Fine-tuned checkpoint")

        ft_local_path = request.get('checkpoint_local_path', None)
        self.source_landmarks_csv = request.get('path_to_csv', None)

        if not os.path.exists(ft_local_path):
            logger.error(f"INFERENCE_024: Fine-tuned checkpoint file does not exist at path: {ft_local_path}")
            return None

        logger.debug(f"INFERENCE_001: Starting optimized inference - project_id={self.project_id}")
        with timer("DeepSpeech Model Initialization"):
            try:
                self._initialize_ds_model(self.inference_opt)
                logger.debug(f"INFERENCE_002: DeepSpeech model initialized")
            except Exception as e:
                logger.error(f"INFERENCE_003: Failed to initialize DeepSpeech model: {str(e)}")
                return None

        name = self.project_id.split("_")[0]
        #local_video_path = request.get('local_video_path', None)
        local_video_path = request['local_video_path']

        default_audio_urls = request['default_audio_urls']
        if default_audio_urls is None:
            default_audio_urls = {}

        standard_answers = request['answer_audio_urls']
        if standard_answers is None:
            standard_answers = []

        audio_files_dict = {}
        logger.debug(f"INFERENCE_013_0: Copying audio files")

        for key in default_audio_urls:
            try:
                value = default_audio_urls[key]
                if value is None:
                    logger.info(f"INFERENCE_013_1: No URL provided for default video type: {key}. Skipping....")
                    continue
                audio_files_dict[key] = value
            except Exception as e:
                logger.error(f"INFERENCE_016: Error copying default audio {key}: {str(e)}")

        for standard_answer in standard_answers:
            try:
                audio_files_dict[standard_answer["answer_id"]] = standard_answer['audio_answer']
            except Exception as e:
                logger.error(f"INFERENCE_019: Error copying standard audio {standard_answer.get('answer_id', 'unknown')}: {str(e)}")

        # Process audio dictionary to create file list
        audio_files = []
        for key, value in audio_files_dict.items():
            audio_files.append((key, '', value))

        logger.debug(f"INFERENCE_034: Found {len(audio_files)} valid audio files to process")
        # print(f"Found {len(audio_files)} valid audio files to process")

        # Create job assignments
        random.shuffle(audio_files)
        assignments = defaultdict(list)
        for i, audio_info in enumerate(audio_files):
            #video_path = video_files[i % len(video_files)]
            #assignments[source_video_path].append(audio_info)
            assignments[local_video_path].append(audio_info)
        
        logger.debug(f"INFERENCE_035: Job assignments created - video_count={len(assignments)}")

        # Process all lipsync jobs
        all_job_results = {}
        final_response = {
            "project_id": self.project_id,
        }

        av_mapping = {
            "welcome_audio": "welcome_video",
            "no_answer_audio": "no_answer_video",
            "acknowledgement_audio": "acknowledgement_video"
        }

        enum_type = "ANSWER_VIDEO"        
        logger.debug(f"INFERENCE_043: Starting lipsync job processing")
        self.inference_opt.pretrained_clip_DINet_path = ft_local_path
        
        with timer("DINet Model Initialization"):
            self._initialize_dinet_model(self.inference_opt)
            
        with timer(f"Processing All Lipsync Jobs ({len(list(assignments.values())[0])} audio files)"):
            for video_path, audios_for_video in assignments.items():
                logger.debug(f"INFERENCE_044: Processing video: {video_path} with {len(audios_for_video)} audio files")
                
                for audio_tuple in audios_for_video:
                    #try:
                    logger.debug(f"INFERENCE_045: Processing audio - answer_id={audio_tuple[0]}")
                    job_result = self.process_lipsync_job(self.inference_opt, video_path, audio_tuple)
                    
                    if job_result is None:
                        logger.error(f"INFERENCE_046: Job returned None for audio={audio_tuple[0]}")
                        continue
                        
                    result_key = os.path.basename(audio_tuple[-1])[:-4]
                    
                    # Default cases
                    if 'welcome' in audio_tuple[0] or 'no_answer' in audio_tuple[0] or 'acknowledgement' in audio_tuple[0]:
                        final_response[av_mapping[audio_tuple[0]]] = job_result
                        enum_type = "PROJECT"
                        logger.debug(f"INFERENCE_047: Processed default audio - type={audio_tuple[0]}")
                    else:
                        if "answer_videos" not in final_response:
                            final_response["answer_videos"] = [{
                                    "answer_id": audio_tuple[0],
                                    "videos": job_result
                                }]
                        else:
                            final_response["answer_videos"].append({
                                    "answer_id": audio_tuple[0],
                                    "videos": job_result
                                })
                        logger.debug(f"INFERENCE_048: Processed standard answer - answer_id={audio_tuple[0]}")
                    #except Exception as e:
                    #    logger.error(f"INFERENCE_049: Job failed for audio={audio_tuple[0]}: {str(e)}")
                    #    print(f"Job failed: {e}")
                    #    continue

        final_response['type'] = enum_type
        logger.debug(f"INFERENCE_050: All jobs completed")
        """
        try:
            self.delete_all_intermediate_files()
            logger.debug(f"INFERENCE_051: Intermediate files deleted successfully")
        except Exception as e:
            logger.error(f"INFERENCE_052: Failed to delete intermediate files: {str(e)}")
        """
        
        total_pipeline_time = time.time() - self.generation_start_time
        TIMING_DATA["Total Pipeline Time"] = round(total_pipeline_time, 4)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"LIPSYNC PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"   Total time: {total_pipeline_time:.2f}s ({total_pipeline_time/60:.2f}m)")
        logger.info(f"   Output directory: {self.output_dir}")
        logger.info(f"{'='*80}\n")
        
        # Print JSON Timing Summary
        logger.info("\nJSON TIMING SUMMARY:")
        print(json.dumps(TIMING_DATA, indent=4))
        logger.info("\n")
        
        return final_response

    def write_video_with_ffmpeg_pipe(self, video_frames, audio_frames, output_path, fps=25):
        """Write video and audio to file using FFMPEG pipe."""
        logger.debug(f"FFMPEG_001: Starting video writing to {output_path}")
        
        if not video_frames:
            logger.error("FFMPEG_002: No video frames to write")
            return

        height, width, _ = video_frames[0].shape
        logger.info(f"FFMPEG_002_1: Video stats - Shape: {video_frames[0].shape}, Dtype: {video_frames[0].dtype}, Count: {len(video_frames)}")
        
        # Prepare audio data
        # audio_frames is list of bytes (chunks)
        # We need to concatenate them
        audio_data = b''.join(audio_frames)
        
        # FFMPEG command
        command = [
            'ffmpeg',
            '-y', # Overwrite
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}',
            '-pix_fmt', 'rgb24',
            '-r', str(fps),
            '-i', '-', # Video from stdin
            '-f', 's16le',
            '-ar', '16000',
            '-ac', '1',
            '-i', 'pipe:3', # Audio from pipe 3
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '23',
            '-c:a', 'aac',
            '-b:a', '128k',
            output_path
        ]
        
        try:
            # Open process with pipes
            # pipe:0 is stdin (video), pipe:3 is extra pipe (audio)
            # Note: passing file descriptor for pipe:3 requires some os level manipulation or using /dev/fd/3 if available
            # A simpler way might be to write audio to a temp file and use it as input, 
            # OR use a complex filter to map inputs.
            # But let's try the standard pipe approach with subprocess.Popen and extra_fds if supported,
            # or just write audio to a temp file for simplicity and reliability.
            
            # Simpler approach: Write audio to temp wav file first (fast), then pipe video
            temp_audio_path = output_path.replace('.mp4', '.wav')
            
            # Convert raw audio bytes to wav file using soundfile
            try:
                audio_np = np.frombuffer(audio_data, dtype=np.int16)
                sf.write(temp_audio_path, audio_np, 16000)
                logger.debug(f"FFMPEG_002_2: Wrote temp audio file to {temp_audio_path}")
            except Exception as e:
                logger.error(f"FFMPEG_002_3: Failed to write temp audio file: {str(e)}")
                # Fallback to raw write if soundfile fails (though unlikely)
                with open(temp_audio_path, 'wb') as f:
                    f.write(audio_data)
            
            command = [
                'ffmpeg',
                '-y',
                '-f', 'rawvideo',
                '-vcodec', 'rawvideo',
                '-s', f'{width}x{height}',
                '-pix_fmt', 'rgb24',
                '-r', str(fps),
                '-i', '-', # Video from stdin
                '-i', temp_audio_path, # Audio from file
                '-c:v', 'h264_nvenc', # GPU Encoder
                '-preset', 'p1',      # Fastest preset for NVENC
                '-cq', '23',          # Constant Quality
                '-pix_fmt', 'yuv420p', # Required for compatibility
                '-c:a', 'aac',
                '-b:a', '128k',
                '-map', '0:v:0',
                '-map', '1:a:0',
                output_path
            ]
            
            logger.info(f"FFMPEG_002_5: Attempting GPU encoding with h264_nvenc")
            
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            # Write video frames to stdin
            try:
                for i, frame in enumerate(video_frames):
                    process.stdin.write(frame.astype('uint8').tobytes())
            except BrokenPipeError:
                # If GPU encoding fails, try CPU fallback
                logger.warning("FFMPEG_003: GPU encoding failed (BrokenPipe), falling back to CPU (libx264)")
                try:
                    out, err = process.communicate()
                    logger.warning(f"FFMPEG_003_1: GPU FFMPEG stderr: {err.decode() if err else 'None'}")
                except:
                    pass
                
                # Re-construct command for CPU
                logger.info(f"FFMPEG_003_2: Retrying with CPU encoding (libx264)")
                
                command = [
                    'ffmpeg',
                    '-y',
                    '-f', 'rawvideo',
                    '-vcodec', 'rawvideo',
                    '-s', f'{width}x{height}',
                    '-pix_fmt', 'rgb24',
                    '-r', str(fps),
                    '-i', '-', # Video from stdin
                    '-i', temp_audio_path, # Audio from file
                    '-c:v', 'libx264',
                    '-preset', 'ultrafast',
                    '-crf', '23',
                    '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac',
                    '-b:a', '128k',
                    '-map', '0:v:0',
                    '-map', '1:a:0',
                    output_path
                ]
                
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )
                
                try:
                    for i, frame in enumerate(video_frames):
                        process.stdin.write(frame.astype('uint8').tobytes())
                except BrokenPipeError:
                    logger.error(f"FFMPEG_003_3: BrokenPipeError writing frame {i} during CPU fallback")
                    out, err = process.communicate()
                    logger.error(f"FFMPEG_003_4: CPU FFMPEG stderr: {err.decode() if err else 'None'}")
                    raise

            out, err = process.communicate()
            
            if process.returncode != 0:
                logger.error(f"FFMPEG_003: FFMPEG failed: {err.decode() if err else 'Unknown error'}")
            else:
                logger.debug(f"FFMPEG_004: Video written successfully")
                
            # Cleanup temp audio
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
                
        except Exception as e:
            logger.error(f"FFMPEG_005: Failed to write video: {str(e)}")
            raise

    def delete_all_intermediate_files(self):
        """Delete all intermediate files created during processing."""
        logger.debug(f"CLEANUP_001: Starting cleanup of intermediate files for project_id={self.project_id}")
        
        project_source_clip_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}'
        project_csv_path_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_landmarks_torchlm'
        project_video_frame_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_frame'
        project_audio_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_audio'
        project_deepspeech_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_deepspeech'
        project_crop_face_dir = f'./asserts/training_data/split_video_25fps_{self.project_id}_crop_face'
        project_json_path = f'./asserts/training_data/jsons_ds/training_json_{self.project_id}.json'
        project_model_weight = f"./asserts/training_model_weight/clip_training_256/netG_model_epoch_{self.project_id}_source_ft.pth"
        project_inference_result_dir = f'./asserts/{self.project_id}_inference_result'
        project_segment_landmarks_dir = f'./asserts/training_data/segment_landmarks_{self.project_id}'

        directories_to_remove = [
            (self.local_data_dir, "Local data directory"),
            #(self.output_dir, "Output directory"),
            (project_source_clip_dir, "Source clip directory"),
            (project_csv_path_dir, "CSV path directory"),
            (project_video_frame_dir, "Video frame directory"),
            (project_audio_dir, "Audio directory"),
            (project_deepspeech_dir, "DeepSpeech directory"),
            (project_crop_face_dir, "Crop face directory"),
            #(project_inference_result_dir, "Inference result directory"),
            (project_segment_landmarks_dir, "Segment landmarks")
        ]
        
        for directory, description in directories_to_remove:
            try:
                if os.path.exists(directory):
                    shutil.rmtree(directory, ignore_errors=True)
                    logger.debug(f"CLEANUP_002: Removed {description}: {directory}")
                else:
                    logger.debug(f"CLEANUP_003: {description} does not exist, skipping: {directory}")
            except Exception as e:
                logger.error(f"CLEANUP_004: Failed to remove {description} {directory}: {str(e)}")
        
        try:
            if hasattr(self, 'segments_dir'):
                if os.path.exists(self.segments_dir):
                    shutil.rmtree(self.segments_dir, ignore_errors=True)
                    logger.debug(f"CLEANUP_005: Removed segments directory: {self.segments_dir}")
                else:
                    logger.debug(f"CLEANUP_006: Segments directory does not exist")
            else:
                logger.debug(f"CLEANUP_007: No segments directory attribute found")
        except AttributeError:
            logger.debug(f"CLEANUP_008: No segments to delete")
            # print("No segments to delete!")
        except Exception as e:
            logger.error(f"CLEANUP_009: Failed to remove segments directory: {str(e)}")

        """
        try:
            if os.path.exists(project_model_weight):
                os.remove(project_model_weight)
                logger.debug(f"CLEANUP_010: Removed project model weight: {project_model_weight}")
            else:
                logger.debug(f"CLEANUP_011: Project model weight does not exist: {project_model_weight}")
        except Exception as e:
            logger.error(f"CLEANUP_012: Failed to remove project model weight {project_model_weight}: {str(e)}")
        """
        try:
            if os.path.exists(project_json_path):
                shutil.rmtree(project_json_path, ignore_errors=True)
                logger.debug(f"CLEANUP_013: Removed project JSON: {project_json_path}")
            else:
                logger.debug(f"CLEANUP_014: Project JSON does not exist: {project_json_path}")
        except Exception as e:
            logger.error(f"CLEANUP_015: Failed to remove project JSON {project_json_path}: {str(e)}")
        
        logger.debug(f"CLEANUP_016: Cleanup completed for project_id={self.project_id}")

if __name__ == "__main__":
    logger.debug(f"MAIN_001: Script started")
    
    #deepspeech_model_path = "./asserts/training_model_weight/deep_speech_model/output_graph.pb"
    deepspeech_model_path = "/app/data/models/lipsync/output_graph.pb"
    ds_model = DeepSpeech(deepspeech_model_path)
    lipsync_pipeline = LipSyncPipeline(ds_model=ds_model)
    
    path_to_video_file = "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4"

    ft_request = {
            "action": "fine_tuning",
            "project_id": "ft_test_000",
            "source_video_path": "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4"
        }

    gen_request = {
            "project_id": "gen_test_000",
            "action": "generation",
            "local_video_path": "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4",
            "checkpoint_local_path": "./asserts/training_model_weight/clip_training_256/netG_model_epoch_ft_test_000_source_ft.pt",
            "path_to_csv": "./asserts/ft_test_000.csv",
            "answer_audio_urls": [
                {
                    "answer_id": "answer_1",
                    "audio_answer": "./asserts/inference_data/audios/answer_1.mp3"  
                }
            ],
            "default_audio_urls": {}
        }
    
    lipsync_pipeline.run_optimized_inference(gen_request)
    #lipsync_pipeline.run_fine_tuning(ft_request)
