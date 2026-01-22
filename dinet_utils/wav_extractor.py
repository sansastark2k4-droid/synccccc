import asyncio
import subprocess
import struct
import io


async def split_audio_to_chunks(input_file, batched_audio_frames, audio_frames, chunk_duration_ms=1000, sample_rate=16000):
    """
    Split audio file into chunks using ffmpeg without disk I/O.
    
    - batched_audio_frames: Contains larger chunks (chunk_duration_ms) as complete WAV files
    - audio_frames: Always contains smallest 40ms raw PCM chunks
    
    Args:
        input_file: Path to input audio file
        batched_audio_frames: List to append large WAV chunks to (will be modified in place)
        audio_frames: List to append 40ms raw PCM chunks to (will be modified in place)
        chunk_duration_ms: Duration of each batched chunk in milliseconds (default: 1000)
        sample_rate: Sample rate in Hz (default: 16000)
    
    Returns:
        Number of batched chunks created
    """
    # Calculate samples per chunk for batched frames
    chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
    bytes_per_sample = 2  # 16-bit audio
    chunk_size_bytes = chunk_samples * bytes_per_sample
    
    # Calculate 40ms chunk size for audio_frames
    small_chunk_samples = int(sample_rate * 40 / 1000)
    small_chunk_size_bytes = small_chunk_samples * bytes_per_sample
    
    # FFmpeg command to convert to 16kHz mono WAV PCM
    cmd = [
        'ffmpeg',
        '-i', input_file,
        '-ar', str(sample_rate),      # Sample rate
        '-ac', '1',                    # Mono channel
        '-f', 's16le',                 # 16-bit PCM little-endian
        '-loglevel', 'error',          # Suppress ffmpeg output
        'pipe:1'                       # Output to stdout
    ]
    
    # Start ffmpeg process
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    
    # Read and chunk the audio data
    buffer = b''
    batch_buffer = b''
    chunk_count = 0
    
    while True:
        # Read data from ffmpeg stdout
        data = await process.stdout.read(8192)
        if not data:
            break
        
        buffer += data
        
        # Process 40ms chunks for audio_frames
        while len(buffer) >= small_chunk_size_bytes:
            small_chunk_data = buffer[:small_chunk_size_bytes]
            buffer = buffer[small_chunk_size_bytes:]
            
            # Add 40ms raw PCM data to audio_frames
            audio_frames.append(small_chunk_data)
            
            # Accumulate into batch buffer
            batch_buffer += small_chunk_data
            
            # When we have enough for a full batch, create WAV chunk
            if len(batch_buffer) >= chunk_size_bytes:
                complete_batch = batch_buffer[:chunk_size_bytes]
                batch_buffer = batch_buffer[chunk_size_bytes:]
                
                wav_chunk = create_wav_chunk(complete_batch, sample_rate)
                batched_audio_frames.append(wav_chunk)
                chunk_count += 1
    
    # Handle remaining data
    # First, process any remaining 40ms chunks
    while len(buffer) >= small_chunk_size_bytes:
        small_chunk_data = buffer[:small_chunk_size_bytes]
        buffer = buffer[small_chunk_size_bytes:]
        audio_frames.append(small_chunk_data)
        batch_buffer += small_chunk_data
    
    # Add any final incomplete 40ms chunk to audio_frames
    if len(buffer) > 0:
        audio_frames.append(buffer)
        batch_buffer += buffer
    
    # Create final batched chunk if there's any remaining data
    if len(batch_buffer) > 0:
        wav_chunk = create_wav_chunk(batch_buffer, sample_rate)
        batched_audio_frames.append(wav_chunk)
        chunk_count += 1
    
    # Wait for ffmpeg to complete
    await process.wait()
    
    return chunk_count


def create_wav_chunk(pcm_data, sample_rate):
    """
    Create a complete WAV file from raw PCM data.
    
    Args:
        pcm_data: Raw PCM audio data (16-bit signed integers, little-endian)
        sample_rate: Sample rate in Hz
    
    Returns:
        Complete WAV file as bytes
    """
    wav_buffer = io.BytesIO()
    
    # WAV parameters
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(pcm_data)
    
    # RIFF header
    wav_buffer.write(b'RIFF')
    wav_buffer.write(struct.pack('<I', 36 + data_size))  # File size - 8
    wav_buffer.write(b'WAVE')
    
    # fmt chunk
    wav_buffer.write(b'fmt ')
    wav_buffer.write(struct.pack('<I', 16))              # fmt chunk size
    wav_buffer.write(struct.pack('<H', 1))               # Audio format (1 = PCM)
    wav_buffer.write(struct.pack('<H', num_channels))    # Number of channels
    wav_buffer.write(struct.pack('<I', sample_rate))     # Sample rate
    wav_buffer.write(struct.pack('<I', byte_rate))       # Byte rate
    wav_buffer.write(struct.pack('<H', block_align))     # Block align
    wav_buffer.write(struct.pack('<H', bits_per_sample)) # Bits per sample
    
    # data chunk
    wav_buffer.write(b'data')
    wav_buffer.write(struct.pack('<I', data_size))       # Data size
    wav_buffer.write(pcm_data)                           # Actual audio data
    
    return wav_buffer.getvalue()


def concatenate_chunks(chunks, output_file, sample_rate=16000):
    """
    Concatenate all WAV chunks back into a single WAV file for verification.
    
    Args:
        chunks: List of WAV file chunks (as bytes)
        output_file: Path to save the concatenated WAV file
        sample_rate: Sample rate in Hz (default: 16000)
    """
    # Extract PCM data from each chunk (skip the 44-byte WAV header)
    pcm_data = b''
    for chunk in chunks:
        # WAV header is 44 bytes, everything after is PCM data
        pcm_data += chunk[44:]
    
    # Create a single WAV file with all concatenated PCM data
    complete_wav = create_wav_chunk(pcm_data, sample_rate)
    
    # Save to file
    with open(output_file, 'wb') as f:
        f.write(complete_wav)
    
    print(f"Concatenated {len(chunks)} chunks into {output_file}")
    print(f"Total duration: {len(pcm_data) / (sample_rate * 2):.2f} seconds")


# Example usage
async def main():
    """Example of how to use the function."""
    batched_chunks = []
    raw_40ms_chunks = []
    
    # Process audio file with 1000ms batches
    num_batches = await split_audio_to_chunks(
        '/workspace/flamai-lipsync-dinet-bare-metal/inference_data/answer_1.mp3',
        batched_chunks,
        raw_40ms_chunks,
        chunk_duration_ms=1000  # 1 second batches
    )
    
    print(f"Created {num_batches} batched chunks (1000ms each)")
    print(f"Created {len(raw_40ms_chunks)} small chunks (40ms each)")
    print(f"Each WAV batch size: {len(batched_chunks[0])} bytes")
    print(f"Each 40ms PCM chunk size: {len(raw_40ms_chunks[0])} bytes")
    print(f"Ratio: ~{len(raw_40ms_chunks) / num_batches:.0f} small chunks per batch")
    
    # Concatenate all WAV chunks back into a single file for sanity check
    concatenate_chunks(batched_chunks, 'output_concatenated.wav')
    
    # Optional: Save first WAV batch to verify
    with open('test_batch_1000ms.wav', 'wb') as f:
        f.write(batched_chunks[0])
    
    # Optional: Save first 40ms raw PCM chunk
    with open('test_chunk_40ms.pcm', 'wb') as f:
        f.write(raw_40ms_chunks[0])

if __name__ == '__main__':
    asyncio.run(main())