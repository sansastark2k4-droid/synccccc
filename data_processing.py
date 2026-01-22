import glob
import os
import subprocess
import cv2
import numpy as np
import json

import torchaudio

from dinet_utils.data_processing import load_landmark_openface,compute_crop_radius
from dinet_utils.deep_speech_tf2 import DeepSpeech

import soundfile as sf
#from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torch

from config.config import DataProcessingOptions

from data_processing_deepspeech import extract_deep_speech
from data_processing_crop_face import crop_face_according_openfaceLM_parallel

def extract_audio(source_video_dir,res_audio_dir):
    '''
    extract audio files from videos
    '''
    if not os.path.exists(source_video_dir):
        raise ('wrong path of video dir')
    if not os.path.exists(res_audio_dir):
        os.mkdir(res_audio_dir)
    video_path_list = glob.glob(os.path.join(source_video_dir, '*.mp4'))
    for video_path in video_path_list:
        print('extract audio from video: {}'.format(os.path.basename(video_path)))
        audio_path = os.path.join(res_audio_dir, os.path.basename(video_path).replace('.mp4', '.wav'))
        cmd = 'ffmpeg -y -i {} -f wav -ar 16000 -ac 1 {}'.format(video_path, audio_path)
        subprocess.call(cmd, shell=True)

def extract_wav2vec2(audio_dir, res_wav2vec2_dir):
    '''Extract wav2vec2 feature
    '''
    device = 'cuda'
    if not os.path.exists(res_wav2vec2_dir):
        os.mkdir(res_wav2vec2_dir)

    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device)

    wav_path_list = glob.glob(os.path.join(audio_dir, '*.wav'))
    for wav_path in wav_path_list:
        video_name = os.path.basename(wav_path).replace('.wav', '')
        res_wv2_path = os.path.join(res_wav2vec2_dir, video_name + '_deepspeech.txt')
        if os.path.exists(res_wv2_path):
            print(f"Wav2Vec2 for {video_name} exists! Skipping.....")
            continue
        print('Extract Wav2Vec2 feature from audio:{}'.format(video_name))

        waveform, sample_rate = torchaudio.load(wav_path)
        waveform = waveform.to(device)

        with torch.inference_mode():
            emission, _ = model(waveform)
            wv2_feature = emission.squeeze()[::2, :]#.permute(1, 0)

        np.savetxt(res_wv2_path, wv2_feature.cpu())

def extract_video_frame(source_video_dir,res_video_frame_dir):
    '''
        extract video frames from videos
    '''
    if not os.path.exists(source_video_dir):
        raise ('wrong path of video dir')
    if not os.path.exists(res_video_frame_dir):
        os.mkdir(res_video_frame_dir)
    video_path_list = glob.glob(os.path.join(source_video_dir, '*.mp4'))
    for video_path in video_path_list:
        video_name = os.path.basename(video_path)
        frame_dir = os.path.join(res_video_frame_dir, video_name.replace('.mp4', ''))

        if os.path.exists(frame_dir):
            print(f"Frames for {video_name} already exist!")
            continue

        if not os.path.exists(frame_dir):
            os.makedirs(frame_dir)

        print('extracting frames from {} ...'.format(video_name))
        videoCapture = cv2.VideoCapture(video_path)
        fps = videoCapture.get(cv2.CAP_PROP_FPS)
        if int(fps) != 25:
            raise ('{} video is not in 25 fps'.format(video_path))
        frames = videoCapture.get(cv2.CAP_PROP_FRAME_COUNT)
        for i in range(int(frames)):
            ret, frame = videoCapture.read()
            result_path = os.path.join(frame_dir, str(i).zfill(6) + '.jpg')
            if os.path.exists(result_path):
                print("Frame already exists!")
            else:
                cv2.imwrite(result_path, frame)


def crop_face_according_openfaceLM(openface_landmark_dir,video_frame_dir,res_crop_face_dir,clip_length):
    '''
      crop face according to openface landmark
    '''
    if not os.path.exists(openface_landmark_dir):
        raise ('wrong path of openface landmark dir')
    if not os.path.exists(video_frame_dir):
        raise ('wrong path of video frame dir')
    if not os.path.exists(res_crop_face_dir):
        os.mkdir(res_crop_face_dir)
    landmark_openface_path_list = glob.glob(os.path.join(openface_landmark_dir, '*.csv'))
    for landmark_openface_path in landmark_openface_path_list:
        video_name = os.path.basename(landmark_openface_path).replace('.csv', '')
        crop_face_video_dir = os.path.join(res_crop_face_dir, video_name)
        if not os.path.exists(crop_face_video_dir):
            os.makedirs(crop_face_video_dir)

        print('cropping face from video: {} ...'.format(video_name))
        landmark_openface_data = load_landmark_openface(landmark_openface_path).astype(np.int_)
        frame_dir = os.path.join(video_frame_dir, video_name)
        if not os.path.exists(frame_dir):
            raise ('run last step to extract video frame')
        if len(glob.glob(os.path.join(frame_dir, '*.jpg'))) != landmark_openface_data.shape[0]:
            raise ('landmark length is different from frame length')
        frame_length = min(len(glob.glob(os.path.join(frame_dir, '*.jpg'))), landmark_openface_data.shape[0])
        end_frame_index = list(range(clip_length, frame_length, clip_length))
        video_clip_num = len(end_frame_index)
        for i in range(video_clip_num):
            first_image = cv2.imread(os.path.join(frame_dir, '000000.jpg'))
            video_h,video_w = first_image.shape[0], first_image.shape[1]
            crop_flag, radius_clip = compute_crop_radius((video_w,video_h),
                                    landmark_openface_data[end_frame_index[i] - clip_length:end_frame_index[i], :,:], random_scale = 1)
            if not crop_flag:
                continue
            radius_clip_1_4 = radius_clip // 4
            print('cropping {}/{} clip from video:{}'.format(i, video_clip_num, video_name))
            res_face_clip_dir = os.path.join(crop_face_video_dir, str(i).zfill(6))
            if not os.path.exists(res_face_clip_dir):
                os.mkdir(res_face_clip_dir)
            for frame_index in range(end_frame_index[i]- clip_length,end_frame_index[i]):
                source_frame_path = os.path.join(frame_dir,str(frame_index).zfill(6)+'.jpg')
                source_frame_data = cv2.imread(source_frame_path)
                frame_landmark = landmark_openface_data[frame_index, :, :]
                crop_face_data = source_frame_data[
                                    frame_landmark[29, 1] - radius_clip:frame_landmark[
                                                                            29, 1] + radius_clip * 2 + radius_clip_1_4,
                                    frame_landmark[33, 0] - radius_clip - radius_clip_1_4:frame_landmark[
                                                                                              33, 0] + radius_clip + radius_clip_1_4,
                                    :].copy()
                res_crop_face_frame_path = os.path.join(res_face_clip_dir, str(frame_index).zfill(6) + '.jpg')
                if os.path.exists(res_crop_face_frame_path):
                    os.remove(res_crop_face_frame_path)
                try:
                    cv2.imwrite(res_crop_face_frame_path, crop_face_data)
                except cv2.error:
                    print("Frame doesn't exist or crop issue! Skipping.....")


def generate_training_json(crop_face_dir,deep_speech_dir,clip_length,res_json_path):
    video_name_list = os.listdir(crop_face_dir)
    video_name_list.sort()
    res_data_dic = {}
    for video_index, video_name in enumerate(video_name_list):
        '''
        if '_clip_' not in video_name:# or '10000' in video_name:
            continue
        '''
        if "whisper" in deep_speech_dir:
            deep_speech_feature_path = os.path.join(deep_speech_dir, video_name + '_whisper.pt')
        else:
            deep_speech_feature_path = os.path.join(deep_speech_dir, video_name + '_deepspeech.txt')
        if not os.path.exists(deep_speech_feature_path):
            #raise ('wrong path of deep speech')
            print("DeepSpeech feature doesn't exist yet! Skipping......")
            continue
        print('Generate training json file :{} {}/{}'.format(video_name,video_index,len(video_name_list)))
        tem_dic = {}
        if "whisper" in deep_speech_dir:
            deep_speech_feature = torch.load(deep_speech_feature_path)
        else:
            deep_speech_feature = np.loadtxt(deep_speech_feature_path)
        video_clip_dir = os.path.join(crop_face_dir, video_name)
        clip_name_list = os.listdir(video_clip_dir)
        clip_name_list.sort()
        video_clip_num = len(clip_name_list)
        clip_data_list = []
        for clip_index, clip_name in enumerate(clip_name_list):
            tem_tem_dic = {}
            clip_frame_dir = os.path.join(video_clip_dir, clip_name)
            frame_path_list = glob.glob(os.path.join(clip_frame_dir, '*.jpg'))
            frame_path_list.sort()
            if len(frame_path_list) != clip_length:
                print("Some issue in frame and clip extraction. Skipping...")
                continue
            start_index = int(float(clip_name) * clip_length)
            assert int(float(os.path.basename(frame_path_list[0]).replace('.jpg', ''))) == start_index
            frame_name_list = [video_name + '/' + clip_name + '/' + os.path.basename(item) for item in frame_path_list]

            #crop_face_path = os.path.join("asserts/training_data/split_video_25fps_crop_face", frame_name_list[0])
            #first_crop_face = cv2.imread(crop_face_path)
            
            #if first_crop_face.shape[1] < 384:
            #    print("Face too small....")
            #    continue

            #print(frame_name_list)
            #1/0
            #print("DSF section: ", deep_speech_feature.shape)
            #print("DSF section: ", deep_speech_feature[start_index:start_index + clip_length, :].shape)
            deep_speech_list = deep_speech_feature[start_index:start_index + clip_length, :].tolist()
            #print("D1: ", len(deep_speech_list))
            #print("D2: ", len(deep_speech_list[0]))
            if len(frame_name_list) != len(deep_speech_list):
                print(' skip video: {}:{}/{}  clip:{}:{}/{} because of different length: {} {}'.format(
                    video_name,video_index,len(video_name_list),clip_name,clip_index,len(clip_name_list),
                    len(frame_name_list),len(deep_speech_list)))
                continue
            tem_tem_dic['frame_name_list'] = frame_name_list
            tem_tem_dic['frame_path_list'] = frame_path_list
            tem_tem_dic['deep_speech_list'] = deep_speech_list
            clip_data_list.append(tem_tem_dic)
        tem_dic['video_clip_num'] = video_clip_num
        tem_dic['clip_data_list'] = clip_data_list
        res_data_dic[video_name] = tem_dic
    if os.path.exists(res_json_path):
        os.remove(res_json_path)
    with open(res_json_path,'w') as f:
        json.dump(res_data_dic,f)


def generate_training_json_wav2vec2(crop_face_dir,wav2vec2_dir,clip_length,res_json_path):
    video_name_list = os.listdir(crop_face_dir)
    video_name_list.sort()
    res_data_dic = {}
    for video_index, video_name in enumerate(video_name_list):
        wav2vec2_feature_path = os.path.join(wav2vec2_dir, video_name + '_wav2vec2.txt')
        if not os.path.exists(wav2vec2_feature_path):
            print("Wav2Vec2 feature doesn't exist yet! Skipping....... Path is ", wav2vec2_feature_path)
            continue
        print('Generate training json file :{} {}/{}'.format(video_name,video_index,len(video_name_list)))
        tem_dic = {}
        wav2vec2_feature = np.loadtxt(wav2vec2_feature_path)
        video_clip_dir = os.path.join(crop_face_dir, video_name)
        clip_name_list = os.listdir(video_clip_dir)
        clip_name_list.sort()
        video_clip_num = len(clip_name_list)
        clip_data_list = []
        for clip_index, clip_name in enumerate(clip_name_list):
            try:
                tem_tem_dic = {}
                clip_frame_dir = os.path.join(video_clip_dir, clip_name)
                frame_path_list = glob.glob(os.path.join(clip_frame_dir, '*.jpg'))
                frame_path_list.sort()
                if len(frame_path_list) != clip_length:
                    print("Some issue in frame and clip extraction. Skipping...")
                    continue
                start_index = int(float(clip_name) * clip_length)
                assert int(float(os.path.basename(frame_path_list[0]).replace('.jpg', ''))) == start_index
                frame_name_list = [video_name + '/' + clip_name + '/' + os.path.basename(item) for item in frame_path_list]
                #print(wav2vec2_feature)
                #1/0
                wav2vec2_list = wav2vec2_feature[start_index:start_index + clip_length, :].tolist()
                if len(frame_name_list) != len(wav2vec2_list):
                    print(' skip video: {}:{}/{}  clip:{}:{}/{} because of different length: {} {}'.format(
                        video_name,video_index,len(video_name_list),clip_name,clip_index,len(clip_name_list),
                        len(frame_name_list),len(wav2vec2_list)))
                tem_tem_dic['frame_name_list'] = frame_name_list
                tem_tem_dic['frame_path_list'] = frame_path_list
                tem_tem_dic['wav2vec2_feature_path'] = wav2vec2_feature_path
                tem_tem_dic['wav2vec2_feature_indices'] = (start_index, start_index + clip_length)
                clip_data_list.append(tem_tem_dic)
            except:
                print("Some issue...skip this clip.")
                continue
        tem_dic['video_clip_num'] = video_clip_num
        tem_dic['clip_data_list'] = clip_data_list
        res_data_dic[video_name] = tem_dic
    if os.path.exists(res_json_path):
        os.remove(res_json_path)
    with open(res_json_path,'w') as f:
        json.dump(res_data_dic,f)


if __name__ == '__main__':
    opt = DataProcessingOptions().parse_args()
    #print(opt)
    ##########  step1: extract video frames
    if opt.extract_video_frame:
        extract_video_frame(opt.source_video_dir, opt.video_frame_dir)
    ##########  step2: extract audio files
    if opt.extract_audio:
        extract_audio(opt.source_video_dir,opt.audio_dir)
    ##########  step3: extract deep speech features
    if opt.extract_deep_speech:
        extract_deep_speech(opt.audio_dir, opt.deep_speech_dir, opt.deep_speech_model, parallel=True, max_batch_size=4, max_workers=4)
    ##########  step3: extract wav2vec2 features
    if opt.extract_wav2vec2:
        extract_wav2vec2(opt.audio_dir, opt.deep_speech_dir)
        #extract_wav2vec2_middle(opt.audio_dir, opt.wav2vec2_dir)
    if opt.extract_whisper:
        extract_whisper_parallel(opt.audio_dir, opt.whisper_dir, model_name='turbo', max_workers=6)
    ##########  step4: crop face images
    if opt.crop_face:
        #crop_face_according_openfaceLM(opt.openface_landmark_dir,opt.video_frame_dir,opt.crop_face_dir,opt.clip_length)
        #'''
        crop_face_according_openfaceLM_parallel(
            opt.openface_landmark_dir,
            opt.video_frame_dir,
            opt.crop_face_dir,
            opt.clip_length,
            max_video_workers=4,
            max_clip_workers=2,
            max_frame_workers=4
        )
        #'''
    ##########  step5: generate training json file
    if opt.generate_training_json:
        #print(opt.deep_speech_dir)
        #1/0
        #generate_training_json(opt.crop_face_dir,opt.whisper_dir,opt.clip_length,opt.json_path)
        generate_training_json(opt.crop_face_dir,opt.deep_speech_dir,opt.clip_length,opt.json_path)
        #generate_training_json(opt.crop_face_dir,opt.wav2vec2_dir,opt.clip_length,opt.json_path)
        #generate_training_json_wav2vec2(opt.crop_face_dir,opt.wav2vec2_dir,opt.clip_length,opt.json_path)
