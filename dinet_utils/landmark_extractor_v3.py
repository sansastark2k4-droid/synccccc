import os
import sys
import glob

import cv2

import torch
import torchlm

from torchlm.tools import faceboxesv2
from torchlm.models import pipnet

import time
import csv

import numpy as np

import argparse

def setup_torchlm(path_to_backbone):
    torchlm.runtime.bind(faceboxesv2(device="cuda"))
    pipnet_model = pipnet(
            backbone="resnet18",
            pretrained=False,
            num_nb=10,
            num_lms=68,
            net_stride=32,
            input_size=256,
            meanface_type="300w",
            backbone_pretrained=False,
            map_location="cuda",
        )
    state_dict = torch.load(path_to_backbone, map_location=torch.device('cuda'))
    pipnet_model.load_state_dict(state_dict)
    torchlm.runtime.bind(pipnet_model)

def get_face_landmarks(image):
    return torchlm.runtime.forward(image)

def get_largest_face(bboxes, landmarks, threshold=0.75):
    face_sizes = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])

    mask_confidence = bboxes[:, 4] >= threshold
    filtered_bboxes = bboxes[mask_confidence]
    filtered_landmarks = landmarks[mask_confidence]
    index_of_largest_face = np.argmax(face_sizes[mask_confidence])

    selected_bounding_box = filtered_bboxes[index_of_largest_face][np.newaxis, :]
    selected_landmarks = filtered_landmarks[index_of_largest_face][np.newaxis, :]

    return selected_bounding_box, selected_landmarks


def get_video_paths(source_video_dir):
    '''Get video paths for input videos
    '''
    current = os.getcwd()
    parent = os.path.dirname(current)
    video_path_list = glob.glob(os.path.join(source_video_dir, '*.mp4'))
    return video_path_list


def extract_and_save_face_landmarks(source_video_path, csv_path_dir="../asserts/training_data/split_video_25fps_landmarks_torchlm"):
    '''Extract landmark details from videos
    '''
    setup_torchlm(path_to_backbone="/app/data/models/lipsync/pipnet_resnet18_10x68x32x256_300w.pth")
    if not os.path.exists(source_video_path):
        raise ('Video does not exist!')

    video_name = os.path.basename(source_video_path)[:-4]
    current = os.getcwd()
    parent = os.path.dirname(current)
    os.makedirs(csv_path_dir, exist_ok=True)

    csv_path = os.path.join(csv_path_dir, video_name + ".csv")

    if os.path.exists(csv_path):
        print("CSV exists for {}".format(video_name))
        return csv_path

    #faulty_videos_dir = os.path.join(parent, 'asserts', 'training_data', 'faulty_videos')
    #os.makedirs(faulty_videos_dir, exist_ok=True)

    print('Extracting landmark details from {} ...'.format(video_name))

    videoCapture = cv2.VideoCapture(source_video_path)

    frames = videoCapture.get(cv2.CAP_PROP_FRAME_COUNT)

    header = ["frame", "face_id", "timestamp", "confidence", "success"]
    header.extend(['x_'+str(i) for i in range(68)])
    header.extend(['y_'+str(i) for i in range(68)])

    rows = []
    for i in range(int(frames)):
        if i % 50 == 0:
            print(f"Processing frame index: {i + 1}")
        csv_row = [str(i+1), "0", "", "", "1"]
        ret, frame = videoCapture.read()

        landmarks, bboxes = get_face_landmarks(frame)

        if len(bboxes) < 1:
            print("Faulty video! There should be at least one face detected in all frames")
            #os.rename(source_video_path, os.path.join(faulty_videos_dir, video_name+'.mp4'))
            return

        try:
            l_bbox, l_landmarks = get_largest_face(bboxes, landmarks, threshold=0.9)
        except ValueError:
            #os.rename(source_video_path, os.path.join(faulty_videos_dir, video_name+'.mp4'))
            return

        csv_row[2] = str(i * 0.04)
        csv_row[3] = str(l_bbox[0][-1])
        csv_row.extend(l_landmarks[0][:, 0])
        csv_row.extend(l_landmarks[0][:, 1])
        rows.append(csv_row)

    with open(csv_path, 'w') as csvfile: 
        csvwriter = csv.writer(csvfile) 
        csvwriter.writerow(header)
        csvwriter.writerows(rows)
    
    return csv_path

def extract_and_save_face_landmarks_dir(source_clip_dir, csv_path_dir):
    video_paths = get_video_paths(source_clip_dir)
    result_csv_paths = []
    for index, svp in enumerate(video_paths):
        st = time.time()
        result_csv_path = extract_and_save_face_landmarks(svp, csv_path_dir)
        result_csv_paths.append(result_csv_path)
        print(f"Video {index + 1}/{len(video_paths)} Time taken: ", time.time() - st)
    return result_csv_paths

if __name__ == '__main__':
    setup_torchlm()
    parser = argparse.ArgumentParser(description="Extract face landmarks from videos using TorchLM.")
    parser.add_argument(
        '--source_video_dir',
        type=str,
        required=True,
        help='Path to the directory containing the source video files.'
    )
    parser.add_argument(
        '--csv_path_dir',
        type=str,
        required=True,
        help='Path to the directory where the output landmark CSV files will be saved.'
    )
    args = parser.parse_args()
    video_paths = get_video_paths(args.source_video_dir)
    #print(args.source_video_dir)
    #print(video_paths)
    for index, svp in enumerate(video_paths):
        st = time.time()
        extract_and_save_face_landmarks(svp, args.csv_path_dir)
        print(f"Video {index + 1}/{len(video_paths)} Time taken: ", time.time() - st)