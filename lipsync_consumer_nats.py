import asyncio
import nats
import json
import subprocess
import os
import sys
import logging
import signal
import numpy as np
import cv2

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

import time

class VideoEncoder:
    def __init__(self, job_id, output_path, width, height, fps, audio_path):
        self.job_id = job_id
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.audio_path = audio_path
        self.frames = {} # Buffer for frames: index -> jpeg_bytes
        self.start_time = time.time()  # Track when job started
        self.first_frame_time = None

    def add_frame(self, index, jpeg_bytes):
        if self.first_frame_time is None:
            self.first_frame_time = time.time()
            logger.info(f"Job {self.job_id}: First frame received after {self.first_frame_time - self.start_time:.2f}s")
        
        self.frames[index] = jpeg_bytes
        if len(self.frames) % 50 == 0:
            elapsed = time.time() - self.start_time
            logger.info(f"Job {self.job_id}: Buffered {len(self.frames)} frames (elapsed: {elapsed:.2f}s)")

    def process_video(self):
        process_start = time.time()
        buffering_time = process_start - self.start_time
        
        logger.info(f"Job {self.job_id}: Processing video from {len(self.frames)} buffered frames...")
        logger.info(f"Job {self.job_id}: Buffering took {buffering_time:.2f}s")
        
        # Sort frames by index to ensure correct order
        sorted_indices = sorted(self.frames.keys())
        
        # Check for missing frames (optional warning)
        if not sorted_indices:
            logger.warning(f"Job {self.job_id}: No frames received!")
            return

        expected_count = sorted_indices[-1] + 1
        if len(sorted_indices) != expected_count:
            logger.warning(f"Job {self.job_id}: Missing frames! Expected {expected_count}, got {len(sorted_indices)}")

        # Decode JPEGs to numpy arrays
        decode_start = time.time()
        logger.info(f"Job {self.job_id}: Decoding {len(sorted_indices)} JPEG frames...")
        video_frames = []
        for idx in sorted_indices:
            # Decode JPEG bytes to numpy array (OpenCV gives BGR format)
            nparr = np.frombuffer(self.frames[idx], np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            # Keep as BGR - FFmpeg will be told to expect bgr24
            video_frames.append(frame)
        
        decode_time = time.time() - decode_start
        logger.info(f"Job {self.job_id}: Decoding completed in {decode_time:.2f}s")
        
        if not video_frames:
            logger.error(f"Job {self.job_id}: Failed to decode frames!")
            return
            
        height, width, _ = video_frames[0].shape
        logger.info(f"Job {self.job_id}: Frame size: {width}x{height}")

        # FFmpeg command for raw video input (bgr24 format like original pipeline)
        cmd = [
            'ffmpeg',
            '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}',
            '-pix_fmt', 'rgb24',  # Data in memory is RGB (due to producer swap)
            '-r', str(self.fps),
            '-i', '-',  # Video from stdin
            '-i', self.audio_path,  # Audio from file
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',  # Added for better streaming
            '-c:a', 'aac',
            '-b:a', '128k',
            '-map', '0:v:0',
            '-map', '1:a:0',
            self.output_path
        ]
        
        try:
            encode_start = time.time()
            logger.info(f"Job {self.job_id}: Starting FFmpeg encoding...")
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
            )
            
            # Write all frames as raw RGB24 data
            for frame in video_frames:
                process.stdin.write(frame.astype('uint8').tobytes())
                
            process.stdin.close()
            process.wait()
            
            encode_time = time.time() - encode_start
            total_time = time.time() - self.start_time
            
            if process.returncode != 0:
                stderr = process.stderr.read().decode()
                logger.error(f"Job {self.job_id}: FFmpeg failed: {stderr}")
            else:
                logger.info(f"Job {self.job_id}: FFmpeg encoding completed in {encode_time:.2f}s")
                logger.info(f"Job {self.job_id}: Video saved to {self.output_path}")
                logger.info(f"Job {self.job_id}: TOTAL TIME: {total_time:.2f}s (buffering: {buffering_time:.2f}s, decoding: {decode_time:.2f}s, encoding: {encode_time:.2f}s)")
                
        except Exception as e:
            logger.error(f"Job {self.job_id}: Error processing video: {e}")
        finally:
            # Clear buffer
            self.frames.clear()

class LipsyncConsumer:
    def __init__(self, nats_host="nats://0.0.0.0:4222"):
        self.nats_host = nats_host
        self.nc = None
        self.active_jobs = {} # job_id -> VideoEncoder

    async def connect(self):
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
        except Exception as e:
            logger.error(f"Failed to connect to NATS: {e}")
            sys.exit(1)

    async def message_handler(self, msg):
        subject = msg.subject
        data = msg.data
        
        # Acknowledge the message immediately (or after processing if strict reliability is needed)
        # For this use case, we ack immediately to prevent redelivery during long processing
        # unless processing fails, but for now let's ack to confirm receipt.
        try:
            await msg.ack()
        except Exception as e:
            logger.warning(f"Failed to ack message: {e}")

        parts = subject.split('.')
        if len(parts) < 3:
            return
            
        job_id = parts[2]
        is_frame = len(parts) > 3 and parts[3] == 'frames'
        
        if is_frame:
            if job_id in self.active_jobs:
                # Parse binary payload: [4 bytes index][jpeg bytes]
                if len(data) > 4:
                    index = int.from_bytes(data[:4], byteorder='big')
                    jpeg_bytes = data[4:]
                    self.active_jobs[job_id].add_frame(index, jpeg_bytes)
            else:
                pass
        else:
            # Control message
            try:
                payload = json.loads(data.decode())
                msg_type = payload.get("type")
                logger.info(f"Received CONTROL message: {msg_type} for job {job_id}")
                
                if msg_type == "start":
                    logger.info(f"Received START for job {job_id}")
                    output_dir = "./asserts/nats_output"
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, f"{job_id}.mp4")
                    
                    self.active_jobs[job_id] = VideoEncoder(
                        job_id,
                        output_path,
                        payload.get("width"),
                        payload.get("height"),
                        payload.get("fps", 25),
                        payload.get("audio_path")
                    )

                    ad_test = payload.get("audio_path")
                    logger.info(f"audio path main {ad_test}")
                    
                elif msg_type == "end":
                    logger.info(f"Received END for job {job_id}")
                    if job_id in self.active_jobs:
                        # Process the video now!
                        self.active_jobs[job_id].process_video()
                        del self.active_jobs[job_id]
                        
            except json.JSONDecodeError:
                logger.error(f"Failed to decode JSON for job {job_id}")

    async def run(self):
        await self.connect()
        
        # Subscribe to all job messages using a Durable Consumer
        # This ensures that if the consumer disconnects, it will resume receiving messages
        # from where it left off when it reconnects.
        await self.js.subscribe("lipsync.job.>", cb=self.message_handler, durable="lipsync_processor")
        logger.info("Subscribed to lipsync.job.> with durable consumer 'lipsync_processor'")
        
        # Keep running
        while True:
            await asyncio.sleep(1)

if __name__ == "__main__":
    consumer = LipsyncConsumer()
    try:
        asyncio.run(consumer.run())
    except KeyboardInterrupt:
        logger.info("Consumer stopped")
