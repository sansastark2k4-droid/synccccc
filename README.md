Download [asserts.zip](https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/asserts.zip) and unzip it to `/asserts` in project root dir.

Download ffmpeg binary from [here](https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/ffmpeg) and move it to project root dir.

Download the pipnet model from [here](https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/pipnet_resnet18_10x68x32x256_300w.pth) and move it to `dinet_utils` subfolder.

Daemon test code is in `test_lipsync_daemon.py`.

**Fast API**
---

Entry point is `app.py`.
Webhook listener is `webhook_listener.py`

Parallel generation requests test: `python test_parallel_generation_requests_v2.py`
Queue based fine-tuning test: `python test_queue_based_ft.py`

If you want to change the webhook listener URL, change the value of `webhook_url` that you pass in the requests for fine-tuning or generation.

Example generation request:

```
{
    "project_id": "gen_parallel_test_An8",
    "local_video_path": "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4",
    "checkpoint_local_path": "./asserts/training_model_weight/clip_training_256/netG_model_epoch_ft_test_000_source_ft.pt",
    "path_to_csv": "./asserts/trupthi_ft_test_001_restricted_sampling.csv",
    "webhook_url": "http://127.0.0.1:5000/receive-result",
    "default_audio_urls": {},
    "answer_audio_urls": [
        {"answer_id": "An8", "audio_answer": "/workspace/Con_Edison_Project/An8.mp3"}
    ]
}
```

Example fine-tuning request

```
{
    "project_id": "ft_queue_test_000",
    "source_video_path": "./asserts/inference_data/videos/trupthi_speaking_half_shot_HD.mp4",
    "webhook_url": "http://127.0.0.1:5000/receive-result"
}
```