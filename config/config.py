import argparse

class DataProcessingOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def parse_args(self):
        self.parser.add_argument('--extract_video_frame', action='store_true', help='extract video frame')
        self.parser.add_argument('--extract_audio', action='store_true', help='extract audio files from videos')
        self.parser.add_argument('--extract_deep_speech', action='store_true', help='extract deep speech features')
        self.parser.add_argument('--extract_wav2vec2', action='store_true', help='extract wav2vec2 features')
        self.parser.add_argument('--extract_whisper', action='store_true', help='extract whisper features')
        self.parser.add_argument('--crop_face', action='store_true', help='crop face')
        self.parser.add_argument('--generate_training_json', action='store_true', help='generate training json file')

        self.parser.add_argument('--source_video_dir', type=str, default=f"./asserts/training_data/split_video_25fps",
                            help='path of source video in 25 fps')
        self.parser.add_argument('--openface_landmark_dir', type=str, default=f"./asserts/training_data/split_video_25fps_landmarks_torchlm",
                            help='path of openface landmark dir')
        self.parser.add_argument('--video_frame_dir', type=str, default=f"./asserts/training_data/split_video_25fps_frame",
                                 help='path of video frames')
        self.parser.add_argument('--audio_dir', type=str, default=f"./asserts/training_data/split_video_25fps_audio",
                            help='path of audios')
        self.parser.add_argument('--deep_speech_dir', type=str, default=f"./asserts/training_data/split_video_25fps_deepspeech",
                                 help='path of deep speech')
        self.parser.add_argument('--wav2vec2_dir', type=str, default=f"./asserts/training_data/split_video_25fps_wav2vec2",
                                 help='path of wav2vec2')
        self.parser.add_argument('--whisper_dir', type=str, default=f"./asserts/training_data/split_video_25fps_whisper",
                                 help='path of whisper')
        self.parser.add_argument('--crop_face_dir', type=str, default=f"./asserts/training_data/split_video_25fps_crop_face",
                            help='path of crop face dir')
        self.parser.add_argument('--json_path', type=str, default=f"./asserts/training_data/training_json.json",
                                 help='path of training json')
        self.parser.add_argument('--clip_length', type=int, default=9, help='clip length')
        self.parser.add_argument('--deep_speech_model', type=str, default=f"./lipsync/asserts/training_model_weight/deep_speech_model/output_graph.pb",
                                 help='path of pretrained deepspeech model')
        self.parser.add_argument('--video_format', type=str, default=f"mp4",
                                 help='Video format')
        return self.parser.parse_args()

class DINetTrainingOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def parse_args(self):
        self.parser.add_argument('--seed', type=int, default=456, help='random seed to use.')
        self.parser.add_argument('--source_channel', type=int, default=3, help='input source image channels')
        self.parser.add_argument('--ref_channel', type=int, default=15, help='input reference image channels')
        self.parser.add_argument('--audio_channel', type=int, default=29, help='input audio channels')
        self.parser.add_argument('--augment_num', type=int, default=32, help='augment training data')
        self.parser.add_argument('--mouth_region_size', type=int, default=64, help='augment training data')
        self.parser.add_argument('--train_data', type=str, default=r"./asserts/training_data/training_json.json",
                            help='path of training json')
        self.parser.add_argument('--batch_size', type=int, default=24, help='training batch size')
        self.parser.add_argument('--lamb_perception', type=int, default=10, help='weight of perception loss')
        self.parser.add_argument('--lamb_syncnet_perception', type=float, default=0.1, help='weight of perception loss')
        self.parser.add_argument('--lr_g', type=float, default=0.0001, help='initial learning rate for adam')
        self.parser.add_argument('--lr_dI', type=float, default=0.0001, help='initial learning rate for adam')
        self.parser.add_argument('--start_epoch', default=0, type=int, help='start epoch in training stage')
        self.parser.add_argument('--end_epoch', default=1000, type=int, help='end epoch in training stage')
        self.parser.add_argument('--non_decay', default=200, type=int, help='num of epoches with fixed learning rate')
        self.parser.add_argument('--decay', default=200, type=int, help='num of linearly decay epochs')
        self.parser.add_argument('--checkpoint', type=int, default=2, help='num of checkpoints in training stage')
        self.parser.add_argument('--result_path', type=str, default=r"./asserts/training_model_weight/frame_training_64",
                                 help='result path to save model')
        self.parser.add_argument('--coarse2fine', action='store_true', help='If true, load pretrained model path.')
        self.parser.add_argument('--coarse_model_path',
                                 default='',
                                 type=str,
                                 help='Save data (.pth) of previous training')
        self.parser.add_argument('--pretrained_syncnet_path',
                                 default='',
                                 type=str,
                                 help='Save data (.pth) of pretrained syncnet')
        self.parser.add_argument('--pretrained_frame_DINet_path',
                                 default='',
                                 type=str,
                                 help='Save data (.pth) of frame trained DINet')
        self.parser.add_argument('--resume_clip_training', type=bool, default=False, help='If resuming clip training, set this to True')

        self.parser.add_argument('--resume_syncnet_training', type=bool, default=False, help='If resuming syncnet training, set this to True')

        self.parser.add_argument('--fine_tuning', type=int, default=-1, help='If fine tuning, set this number of fine tuning epochs')        
        # =========================  Discriminator ==========================
        self.parser.add_argument('--D_num_blocks', type=int, default=4, help='num of down blocks in discriminator')
        self.parser.add_argument('--D_block_expansion', type=int, default=64, help='block expansion in discriminator')
        self.parser.add_argument('--D_max_features', type=int, default=256, help='max channels in discriminator')
        # ===================================================================
        self.parser.add_argument('--focus_video_name',
                                default=None,
                                type=str,
                                help='Focus on this actor for fine_tuning')
        self.parser.add_argument('--max_iterations', type=int, default=500,
                                help='Number of iterations to run before a graceful exit.')

        # ===================================================================
        self.parser.add_argument('--warm_up_phase',
                                 default=False,
                                 type=bool,
                                 help='No GAN loss involved, only L1 and sync')
        
        # ====================== TREPA Loss Settings =========================
        self.parser.add_argument('--clip_length', type=int, default=16,
                                 help='Number of frames per clip (16 for TREPA)')
        self.parser.add_argument('--use_trepa', type=bool, default=True,
                                 help='Whether to use TREPA temporal loss')
        self.parser.add_argument('--lamb_trepa', type=float, default=0.5,
                                 help='Weight for TREPA temporal loss')
        self.parser.add_argument('--trepa_ckpt_path', type=str,
                                 default='checkpoints/auxiliary/vit_g_hybrid_pt_1200e_ssv2_ft.pth',
                                 help='Path to VideoMAE v2 checkpoint for TREPA')
        self.parser.add_argument('--trepa_gradient_checkpointing', type=bool, default=True,
                                 help='Use gradient checkpointing for TREPA (saves VRAM)')
        # ===================================================================
        
        return self.parser.parse_args()


class DINetInferenceOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def parse_args(self):
        self.parser.add_argument('--source_channel', type=int, default=3, help='channels of source image')
        self.parser.add_argument('--ref_channel', type=int, default=15, help='channels of reference image')
        self.parser.add_argument('--audio_channel', type=int, default=29, help='channels of audio feature')
        self.parser.add_argument('--mouth_region_size', type=int, default=256, help='help to resize window')
        self.parser.add_argument('--source_video_path',
                                 default='./asserts/examples/test4.mp4',
                                 type=str,
                                 help='path of source video')
        self.parser.add_argument('--source_openface_landmark_path',
                                 default='',
                                 type=str,
                                 help='path of detected openface landmark')
        self.parser.add_argument('--driving_audio_path',
                                 default='./asserts/examples/driving_audio_1.wav',
                                 type=str,
                                 help='path of driving audio')
        self.parser.add_argument('--source_audio_path',
                                 default='',
                                 type=str,
                                 help='path of driving audio')
        self.parser.add_argument('--pretrained_clip_DINet_path',
                                 default='./asserts/clip_training_DINet_256mouth.pth',
                                 type=str,
                                 help='pretrained model of DINet(clip trained)')
        self.parser.add_argument('--deepspeech_model_path',
                                 default='./lipsync/asserts/training_model_weight/deep_speech_model/output_graph.pb',
                                 type=str,
                                 help='path of deepspeech model')
        self.parser.add_argument('--res_video_dir',
                                 default='./asserts/inference_result',
                                 type=str,
                                 help='path of generated videos')
        self.parser.add_argument('--mask_video_path', type=str, default='', required=False, help='Path to mask video')
        self.parser.add_argument('--mask', type=str, default='full_face', help='What kind of mask to use(lower half/full face)')
        self.parser.add_argument('--mask_padding', type=int, default=0, help='Pixels of padding to put around mask')

        self.parser.add_argument('--trim_to_original_video', type=bool, default=True, help='Trim to original video length')
        self.parser.add_argument('--silencing', type=str, default="True", help='In phases of dubbing silence, use last source frame as ref frame before dubbing silence')
        self.parser.add_argument('--source_dubbing_mismatch_threshold', type=float, default=0, help='Use silencing logic only in sections with X seconds of mismatch')
        self.parser.add_argument('--neutralization', type=str, default="False", help='Neutralize face in sections with dubbed silence, use neutral face as reference')
        self.parser.add_argument('--video_format', type=str, default=f"mp4", help='Video format')
        self.parser.add_argument('--single_frame', type=int, default=None, help='Index for case of single frame extended video')
        self.parser.add_argument('--ref_frames', type=str, required=False, default="", help='Comma-separated list of integers')

        self.parser.add_argument('--swin_ir', type=str, required=False, default="", help='Path to SWIN-IR model')

        self.parser.add_argument('--source_videos_dir', type=str, required=False, help='Path to the folder containing source videos.')
        self.parser.add_argument('--output_dir', type=str, default='./results', help='Base directory for all output files.')

        self.parser.add_argument('--project_id', type=str, required=False, help='Project ID')

        return self.parser.parse_args()