"""
DINet Dataset for Fine-Tuning with 16-frame clip support.
Supports both 5-frame (original) and 16-frame (TREPA) training modes.
"""

import torch
import numpy as np
import json
import random
import cv2

from torch.utils.data import Dataset, Sampler


def get_data(json_name, augment_num):
    """Load training data from JSON file."""
    print('start loading data')
    with open(json_name, 'r') as f:
        data_dic = json.load(f)
    data_dic_name_list = []
    for augment_index in range(augment_num):
        for video_name in data_dic.keys():
            data_dic_name_list.append(video_name)
    random.shuffle(data_dic_name_list)
    print('finish loading')
    return data_dic_name_list, data_dic


class FocusBatchSampler(Sampler):
    """Batch sampler ensuring minimum focus video samples per batch."""
    
    def __init__(self, dataset, batch_size, min_focus_samples):
        self.dataset = dataset
        self.batch_size = batch_size
        self.min_focus_samples = min_focus_samples

        if self.min_focus_samples < 1:
            self.min_focus_samples = 1

        if not self.dataset.focus_video_name:
            raise ValueError("FocusBatchSampler requires the dataset to have a focus_video_name.")

        self.focus_indices = list(range(self.dataset.focus_partition))
        self.other_indices = list(range(self.dataset.focus_partition, len(self.dataset)))

        self.num_other_samples = self.batch_size - self.min_focus_samples
        if self.num_other_samples < 0:
            raise ValueError("batch_size must be >= min_focus_samples.")

    def __iter__(self):
        random.shuffle(self.focus_indices)
        random.shuffle(self.other_indices)
        
        focus_iter = iter(self.focus_indices)
        other_iter = iter(self.other_indices)
        
        while True:
            try:
                batch = []
                for _ in range(self.min_focus_samples):
                    batch.append(next(focus_iter))
                for _ in range(self.num_other_samples):
                    batch.append(next(other_iter))
                random.shuffle(batch)
                yield batch
            except StopIteration:
                break

    def __len__(self):
        if self.num_other_samples == 0:
            return len(self.focus_indices) // self.min_focus_samples
        return min(
            len(self.focus_indices) // self.min_focus_samples,
            len(self.other_indices) // self.num_other_samples
        )


class DINetDataset(Dataset):
    """
    DINet Dataset with configurable clip length for TREPA support.
    
    Args:
        path_json: Path to training JSON file
        augment_num: Number of augmentation passes
        mouth_region_size: Size of the mouth region crop
        focus_video_name: Name of video to focus on for fine-tuning
        clip_length: Number of frames per clip (5 original, 16 for TREPA)
    """
    
    def __init__(self, path_json, augment_num, mouth_region_size, 
                 focus_video_name=None, clip_length=5):
        super(DINetDataset, self).__init__()
        
        self.data_dic_name_list, self.data_dic = get_data(path_json, augment_num)
        self.mouth_region_size = mouth_region_size
        self.radius = mouth_region_size // 2
        self.radius_1_4 = self.radius // 4
        self.img_h = self.radius * 3 + self.radius_1_4
        self.img_w = self.radius * 2 + self.radius_1_4 * 2
        self.length = len(self.data_dic_name_list)
        self.focus_video_name = focus_video_name
        self.clip_length = clip_length
        
        # Filter videos that have enough clips for training
        min_clips_required = 2  # Need at least 2 clips for reference sampling
        
        if self.focus_video_name:
            other_video_keys = [
                k for k in self.data_dic.keys() 
                if k != self.focus_video_name and len(self.data_dic[k].get('clip_data_list', [])) >= min_clips_required
            ]
            self.other_video_keys = other_video_keys if other_video_keys else [self.focus_video_name]
            self.focus_partition = self.length // 2
        else:
            self.other_video_keys = [
                k for k in self.data_dic.keys()
                if len(self.data_dic[k].get('clip_data_list', [])) >= min_clips_required
            ]
            if not self.other_video_keys:
                self.other_video_keys = list(self.data_dic.keys())
            self.focus_partition = 0
        
        print(f"[Dataset] Total videos: {len(self.data_dic)}, Valid other videos: {len(self.other_video_keys)}, clip_length: {self.clip_length}")

    def __getitem__(self, index, _retry_count=0):
        # Prevent infinite recursion
        max_retries = min(100, self.length)
        if _retry_count >= max_retries:
            # Return a sample from the focus video as fallback
            fallback_video = self.focus_video_name if self.focus_video_name else self.other_video_keys[0]
            return self._get_sample_from_video(fallback_video, index)
        
        try:
            if self.focus_video_name and index < self.focus_partition:
                video_name = self.focus_video_name
            else:
                video_name = random.choice(self.other_video_keys)

            video_clip_num = len(self.data_dic[video_name].get('clip_data_list', []))
            
            # Handle case when video has no clips
            if video_clip_num == 0:
                return self.__getitem__((index + 1) % self.length, _retry_count + 1)
            
            source_anchor = random.randint(0, video_clip_num - 1)

            clip_data = self.data_dic[video_name]['clip_data_list'][source_anchor]
            source_image_path_list = clip_data['frame_path_list']
            deep_speech_data = clip_data['deep_speech_list']
            
            available_frames = len(source_image_path_list)
            required_frames = self.clip_length + 4
            
            if available_frames < required_frames:
                return self.__getitem__((index + 1) % self.length, _retry_count + 1)
            
            max_start = available_frames - self.clip_length - 2
            clip_start_index = random.randint(2, max(2, max_start))
            source_flip_flag = 0.75

            source_clip_list = []
            source_clip_mask_list = []
            deep_speech_list = []
            reference_clip_list = []

            for frame_offset in range(self.clip_length):
                source_frame_index = clip_start_index + frame_offset
                
                if source_frame_index >= len(source_image_path_list):
                    source_frame_index = len(source_image_path_list) - 1
                
                source_image_data = cv2.imread(source_image_path_list[source_frame_index])[:, :, ::-1]
                source_image_data = cv2.resize(source_image_data, (self.img_w, self.img_h)) / 255.0
                
                if source_flip_flag <= 0.5:
                    source_image_data = cv2.flip(source_image_data, 1)
                
                source_clip_list.append(source_image_data)
                
                source_image_mask = source_image_data.copy()
                source_image_mask[
                    self.radius:self.radius + self.mouth_region_size,
                    self.radius_1_4:self.radius_1_4 + self.mouth_region_size, :
                ] = 0
                source_clip_mask_list.append(source_image_mask)

                ds_start = max(0, source_frame_index - 2)
                ds_end = min(len(deep_speech_data), source_frame_index + 3)
                deepspeech_array = np.array(deep_speech_data[ds_start:ds_end])
                
                if deepspeech_array.shape[0] < 5:
                    pad_before = max(0, 2 - source_frame_index)
                    pad_after = 5 - deepspeech_array.shape[0] - pad_before
                    deepspeech_array = np.pad(
                        deepspeech_array, 
                        ((pad_before, pad_after), (0, 0)), 
                        mode='edge'
                    )
                
                deep_speech_list.append(deepspeech_array)

                reference_frame_list = []
                reference_anchor_list = [
                    random.choice([source_anchor - 1, source_anchor + 1]) % video_clip_num 
                    for _ in range(5)
                ]

                for reference_anchor in reference_anchor_list:
                    ref_clip_data = self.data_dic[video_name]['clip_data_list'][reference_anchor]
                    ref_frame_path_list = ref_clip_data['frame_path_list']
                    reference_random_index = random.randint(0, len(ref_frame_path_list) - 1)
                    reference_frame_path = ref_frame_path_list[reference_random_index]
                    reference_frame_data = cv2.imread(reference_frame_path)[:, :, ::-1]
                    reference_frame_data = cv2.resize(reference_frame_data, (self.img_w, self.img_h)) / 255.0

                    if source_flip_flag <= 0.5:
                        reference_frame_data = cv2.flip(reference_frame_data, 1)
                    
                    reference_frame_list.append(reference_frame_data)
                
                reference_clip_list.append(np.concatenate(reference_frame_list, 2))

            source_clip = np.stack(source_clip_list, 0)
            source_clip_mask = np.stack(source_clip_mask_list, 0)
            deep_speech_clip = np.stack(deep_speech_list, 0)
            reference_clip = np.stack(reference_clip_list, 0)
            
            ds_full_start = max(0, clip_start_index - 2)
            ds_full_end = min(len(deep_speech_data), clip_start_index + self.clip_length + 2)
            deep_speech_full = np.array(deep_speech_data[ds_full_start:ds_full_end])

            source_clip = torch.from_numpy(source_clip).float().permute(0, 3, 1, 2)
            source_clip_mask = torch.from_numpy(source_clip_mask).float().permute(0, 3, 1, 2)
            reference_clip = torch.from_numpy(reference_clip).float().permute(0, 3, 1, 2)
            deep_speech_clip = torch.from_numpy(deep_speech_clip).float().permute(0, 2, 1)
            deep_speech_full = torch.from_numpy(deep_speech_full).permute(1, 0)
            
            return source_clip, source_clip_mask, reference_clip, deep_speech_clip, deep_speech_full
            
        except Exception as e:
            return self.__getitem__((index + 1) % self.length, _retry_count + 1)
    
    def _get_sample_from_video(self, video_name, index):
        """Fallback method to get a sample from a specific video."""
        try:
            clip_data_list = self.data_dic[video_name].get('clip_data_list', [])
            if not clip_data_list:
                raise ValueError(f"No clips for video {video_name}")
            
            source_anchor = index % len(clip_data_list)
            clip_data = clip_data_list[source_anchor]
            source_image_path_list = clip_data['frame_path_list']
            deep_speech_data = clip_data['deep_speech_list']
            
            # Use minimum required frames, padding if necessary
            clip_start_index = min(2, len(source_image_path_list) - self.clip_length - 1)
            clip_start_index = max(0, clip_start_index)
            
            source_clip_list = []
            source_clip_mask_list = []
            deep_speech_list = []
            reference_clip_list = []
            
            for frame_offset in range(self.clip_length):
                source_frame_index = min(clip_start_index + frame_offset, len(source_image_path_list) - 1)
                
                source_image_data = cv2.imread(source_image_path_list[source_frame_index])[:, :, ::-1]
                source_image_data = cv2.resize(source_image_data, (self.img_w, self.img_h)) / 255.0
                source_clip_list.append(source_image_data)
                
                source_image_mask = source_image_data.copy()
                source_image_mask[
                    self.radius:self.radius + self.mouth_region_size,
                    self.radius_1_4:self.radius_1_4 + self.mouth_region_size, :
                ] = 0
                source_clip_mask_list.append(source_image_mask)
                
                ds_start = max(0, source_frame_index - 2)
                ds_end = min(len(deep_speech_data), source_frame_index + 3)
                deepspeech_array = np.array(deep_speech_data[ds_start:ds_end])
                
                if deepspeech_array.shape[0] < 5:
                    pad_size = 5 - deepspeech_array.shape[0]
                    deepspeech_array = np.pad(deepspeech_array, ((0, pad_size), (0, 0)), mode='edge')
                
                deep_speech_list.append(deepspeech_array)
                
                # Use same frame as reference if no other clips available
                reference_frame_list = [source_image_data for _ in range(5)]
                reference_clip_list.append(np.concatenate(reference_frame_list, 2))
            
            source_clip = np.stack(source_clip_list, 0)
            source_clip_mask = np.stack(source_clip_mask_list, 0)
            deep_speech_clip = np.stack(deep_speech_list, 0)
            reference_clip = np.stack(reference_clip_list, 0)
            
            ds_full_start = max(0, clip_start_index - 2)
            ds_full_end = min(len(deep_speech_data), clip_start_index + self.clip_length + 2)
            deep_speech_full = np.array(deep_speech_data[ds_full_start:ds_full_end])
            
            source_clip = torch.from_numpy(source_clip).float().permute(0, 3, 1, 2)
            source_clip_mask = torch.from_numpy(source_clip_mask).float().permute(0, 3, 1, 2)
            reference_clip = torch.from_numpy(reference_clip).float().permute(0, 3, 1, 2)
            deep_speech_clip = torch.from_numpy(deep_speech_clip).float().permute(0, 2, 1)
            deep_speech_full = torch.from_numpy(deep_speech_full).permute(1, 0)
            
            return source_clip, source_clip_mask, reference_clip, deep_speech_clip, deep_speech_full
        except Exception as e:
            raise RuntimeError(f"Failed to get sample from video {video_name}: {e}")

    def __len__(self):
        return self.length
