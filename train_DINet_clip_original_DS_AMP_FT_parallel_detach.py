# train_DINet_clip_original_DS_AMP_FT_parallel_detach.py

from models.Discriminator import Discriminator
from models.VGG_old import Vgg19
import lpips

#from pytorch_msssim import ssim, ms_ssim

#from models.DINet_onnx_compatible import DINet
from models.DINet_onnx_compatible_improved_AdaAT import DINet

from models.Syncnet import SyncNetPerception
from dinet_utils.training_utils import get_scheduler, update_learning_rate, GANLoss
from config.config import DINetTrainingOptions
from sync_batchnorm import convert_model
from torch.utils.data import DataLoader
from dataset.dataset_DINet_clip_FT import DINetDataset, FocusBatchSampler

from torch.cuda.amp import autocast, GradScaler

import torch
import torch.nn as nn
import torch.optim as optim
import os
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import gc

# TREPA Loss for temporal consistency
from trepa.loss import TREPALoss, reshape_for_trepa

def extract_gv_frames(frames_tensor, batch_size, clip_length, gv_num_frames=5, start_index=5):
    """
    Args:
        frames_tensor: [batch_size * clip_length, C, H, W] - all frames flattened
        batch_size: Number of samples in batch
        clip_length: Total frames per sample (e.g., 16)
        gv_num_frames: Number of frames for GV loss (default 5)
        start_index: Starting frame index (default 5)
    
    Returns:
        [batch_size, gv_num_frames * C, H, W] - frames formatted for discriminator if flattened
        OR
        If used for slicing, returns indices logic usually.
        Actually, this function returns [batch_size, 5*C, H, W] for net_dV.
    """
    C, H, W = frames_tensor.shape[1], frames_tensor.shape[2], frames_tensor.shape[3]
    
    # Reshape to [batch_size, clip_length, C, H, W]
    frames_reshaped = frames_tensor.view(clip_length, batch_size, C, H, W).permute(1, 0, 2, 3, 4)
    
    # Select frames 6-10 (indices 5-9)
    # Ensure we don't go out of bounds if clip_length is small
    if start_index + gv_num_frames > clip_length:
        start_index = 0
        
    gv_frames = frames_reshaped[:, start_index:start_index+gv_num_frames, :, :, :]  # [batch_size, 5, C, H, W]
    
    # Reshape to [batch_size, 5*C, H, W] for discriminator
    gv_frames = gv_frames.reshape(batch_size, gv_num_frames * C, H, W)
    
    return gv_frames

def extract_frames_for_loss(frames_tensor, batch_size, clip_length, num_frames=5, start_index=5):
    """
    Extract specific frames for pixel-wise losses (L1, LPIPS, etc)
    Returns [batch_size * num_frames, C, H, W]
    """
    C, H, W = frames_tensor.shape[1], frames_tensor.shape[2], frames_tensor.shape[3]
    frames_reshaped = frames_tensor.view(clip_length, batch_size, C, H, W).permute(1, 0, 2, 3, 4) # [B, T, C, H, W]
    
    if start_index + num_frames > clip_length:
        start_index = 0
        
    selected_frames = frames_reshaped[:, start_index:start_index+num_frames, :, :, :] # [B, 5, C, H, W]
    
    # Flatten back to [B*5, C, H, W] for losses that expect batch dimension
    return selected_frames.permute(1, 0, 2, 3, 4).reshape(batch_size * num_frames, C, H, W)


def find_free_port():
    """Find a free port to use for distributed training."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port

def setup_ddp(rank, world_size, master_port):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(master_port)
    
    # Set device BEFORE init_process_group
    torch.cuda.set_device(rank)
    
    # Initialize with explicit device specification
    dist.init_process_group(
        backend="nccl",
        init_method='env://',
        rank=rank,
        world_size=world_size
    )

def cleanup_ddp():
    """Clean up the distributed environment."""
    dist.destroy_process_group()

def cleanup_gpu_memory(rank, models, optimizers, schedulers, data_loader):
    """
    Explicitly clean up GPU memory by deleting all references and clearing cache.
    
    Args:
        rank: The GPU rank
        models: List of models to delete
        optimizers: List of optimizers to delete
        schedulers: List of schedulers to delete
        data_loader: DataLoader to delete
    """
    if rank == 0:
        print("\n" + "=" * 80)
        print("Starting GPU memory cleanup...")
        print("=" * 80)
    
    # Delete models
    for model in models:
        if model is not None:
            del model
    
    # Delete optimizers
    for optimizer in optimizers:
        if optimizer is not None:
            del optimizer
    
    # Delete schedulers
    for scheduler in schedulers:
        if scheduler is not None:
            del scheduler
    
    # Delete data loader
    if data_loader is not None:
        del data_loader
    
    # Force garbage collection
    gc.collect()
    
    # Clear CUDA cache
    torch.cuda.empty_cache()
    
    # Synchronize to ensure all operations are complete
    torch.cuda.synchronize()
    
    if rank == 0:
        # Print memory stats after cleanup
        allocated = torch.cuda.memory_allocated(rank) / 1024**3
        reserved = torch.cuda.memory_reserved(rank) / 1024**3
        print(f"GPU {rank} - Memory allocated: {allocated:.2f} GB")
        print(f"GPU {rank} - Memory reserved: {reserved:.2f} GB")
        print("GPU memory cleanup complete")
        print("=" * 80 + "\n")

def train(rank, world_size, opt, master_port, max_iterations):
    """
    Core training function executed by each GPU process.
    
    This function handles model setup, data loading, training loop, and graceful exit.
    """
    
    # Setup DDP
    setup_ddp(rank, world_size, master_port)
    
    if rank == 0:
        print(f"Using {world_size} GPUs with DistributedDataParallel")
    
    # Store references for cleanup
    models = []
    optimizers = []
    schedulers = []
    training_data_loader = None
    
    try:
        # ============================================================================
        # Load data with custom sampler - each rank gets different data
        # ============================================================================
        """
        train_data = DINetDataset(
            path_json=opt.train_data, 
            augment_num=opt.augment_num, 
            mouth_region_size=opt.mouth_region_size, 
            focus_video_name=f"{opt.focus_video_name}_source",
            batch_size=opt.batch_size,
            min_focus_samples=opt.batch_size - 1,
            num_iterations=400
        )
        """

        train_data = DINetDataset(
            path_json=opt.train_data, 
            augment_num=opt.augment_num, 
            mouth_region_size=opt.mouth_region_size, 
            focus_video_name=f"{opt.focus_video_name}",
            clip_length=opt.clip_length  # 16 for TREPA support
        )

        batch_sampler = FocusBatchSampler(
            dataset=train_data, 
            batch_size=opt.batch_size, 
            min_focus_samples=opt.batch_size - 2
        )
        
        training_data_loader = DataLoader(
            dataset=train_data,
            batch_sampler=batch_sampler,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )
        
        if rank == 0:
            print(f"Training data loader length: {len(training_data_loader)}")

        # ============================================================================
        # Initialize networks on the specific GPU for this rank
        # ============================================================================
        if rank == 0:
            print("Initializing networks...")

        device = torch.device(f'cuda:{rank}')
        
        net_g = DINet(opt.source_channel, opt.ref_channel, opt.audio_channel).to(device)
        net_dI = Discriminator(opt.source_channel, opt.D_block_expansion, 
                               opt.D_num_blocks, opt.D_max_features).to(device)
        net_dV = Discriminator(opt.source_channel * 5, opt.D_block_expansion, 
                               opt.D_num_blocks, opt.D_max_features).to(device)
        net_vgg = Vgg19().to(device)
        net_lpips = lpips.LPIPS(net='vgg').cuda()
        net_lipsync = SyncNetPerception(opt.pretrained_syncnet_path).to(device)

        # Initialize TREPA loss for temporal consistency (only on rank 0 to save VRAM)
        trepa_loss_fn = None
        if opt.use_trepa and rank == 0:
            if rank == 0:
                print(f"Initializing TREPA loss with checkpoint: {opt.trepa_ckpt_path}")
            trepa_loss_fn = TREPALoss(
                device=device,
                ckpt_path=opt.trepa_ckpt_path,
                with_cp=opt.trepa_gradient_checkpointing
            )

        # ============================================================================
        # Load weights on rank 0, then broadcast to all ranks
        # ============================================================================
        if rank == 0:
            print('Loading frame trained DINet weight from: {}'.format(opt.pretrained_frame_DINet_path))
            checkpoint = torch.load(opt.pretrained_frame_DINet_path, map_location=device)
            
            def load_state_dict_flexible(model, state_dict):
                """Load state dict handling 'module.' prefix"""
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith('module.') else k
                    new_state_dict[name] = v
                model.load_state_dict(new_state_dict)
                return model
            
            net_g = load_state_dict_flexible(net_g, checkpoint['state_dict']['net_g'])
            net_dI = load_state_dict_flexible(net_dI, checkpoint['state_dict']['net_dI'])
            if 'net_dV' in checkpoint['state_dict']:
                net_dV = load_state_dict_flexible(net_dV, checkpoint['state_dict']['net_dV'])
            
            print("Weights loaded successfully on rank 0")
        
        dist.barrier()
        
        if rank == 0:
            print("Broadcasting model parameters from rank 0...")
        
        for model in [net_g, net_dI, net_dV, net_vgg, net_lipsync]:
            for param in model.parameters():
                dist.broadcast(param.data, src=0)
            for buffer in model.buffers():
                dist.broadcast(buffer.data, src=0)
        
        dist.barrier()
        
        if rank == 0:
            print("Model parameters broadcasted to all ranks")

        # ============================================================================
        # Wrap with DDP and convert batch norm
        # ============================================================================
        net_g = convert_model(net_g)
        net_g = DDP(net_g, device_ids=[rank], output_device=rank, find_unused_parameters=True, broadcast_buffers=True)
        net_dI = DDP(net_dI, device_ids=[rank], output_device=rank, find_unused_parameters=True, broadcast_buffers=True)
        net_dV = DDP(net_dV, device_ids=[rank], output_device=rank, find_unused_parameters=True, broadcast_buffers=True)
        
        # Store model references for cleanup
        models = [net_g, net_dI, net_dV, net_vgg, net_lipsync]
        
        if rank == 0:
            print("DDP wrapping complete")

        # ============================================================================
        # Setup optimizers and training components
        # ============================================================================
        optimizer_g = optim.Adam(net_g.parameters(), lr=opt.lr_g)
        optimizer_dI = optim.Adam(net_dI.parameters(), lr=opt.lr_g)
        optimizer_dV = optim.Adam(net_dV.parameters(), lr=opt.lr_g)
        
        optimizers = [optimizer_g, optimizer_dI, optimizer_dV]

        criterionGAN = GANLoss().to(device)
        criterionL1 = nn.L1Loss().to(device)
        criterionMSE = nn.MSELoss().to(device)
        
        net_g_scheduler = get_scheduler(optimizer_g, opt.non_decay, opt.decay)
        net_dI_scheduler = get_scheduler(optimizer_dI, opt.non_decay, opt.decay)
        net_dV_scheduler = get_scheduler(optimizer_dV, opt.non_decay, opt.decay)
        
        schedulers = [net_g_scheduler, net_dI_scheduler, net_dV_scheduler]
        
        real_tensor = torch.tensor(1.0).to(device)

        scaler_g = GradScaler()
        scaler_dI = GradScaler()
        scaler_dV = GradScaler()
        
        if rank == 0:
            print("=" * 80)
            print("Starting training loop...")
            print("=" * 80)

        # ============================================================================
        # Start training loop
        # ============================================================================
        # This tensor will be used to signal when to exit the training loop.
        should_exit_training = torch.tensor([0], dtype=torch.int, device=device)

        for epoch in range(opt.start_epoch, opt.end_epoch):
            net_g.train()
            net_dI.train()
            net_dV.train()
            
            for iteration, data in enumerate(training_data_loader):
                try:
                    # Forward pass
                    source_clip, source_clip_mask, reference_clip, deep_speech_clip, deep_speech_full = data
                    source_clip = torch.cat(torch.split(source_clip, 1, dim=1), 0).squeeze(1).float().to(device, non_blocking=True)
                    source_clip_mask = torch.cat(torch.split(source_clip_mask, 1, dim=1), 0).squeeze(1).float().to(device, non_blocking=True)
                    reference_clip = torch.cat(torch.split(reference_clip, 1, dim=1), 0).squeeze(1).float().to(device, non_blocking=True)
                    deep_speech_clip = torch.cat(torch.split(deep_speech_clip, 1, dim=1), 0).squeeze(1).float().to(device, non_blocking=True)
                    deep_speech_full = deep_speech_full.float().to(device, non_blocking=True)

                    fake_out = net_g(source_clip_mask, reference_clip, deep_speech_clip)

                    loss_dI = torch.tensor(0.0).to(device)
                    loss_dV = torch.tensor(0.0).to(device)
                    l1_loss = -1 # Initialize loss for logging

                    # ============================================================================
                    #  Discriminator and Generator Training Logic (as in original)
                    # ============================================================================
                    if not opt.warm_up_phase:
                        # (1) Update DI network - Slice inputs to frames 6-10 (indices 5-9)
                        with autocast():
                            optimizer_dI.zero_grad()
                            
                            clip_length = train_data.clip_length
                            if clip_length >= 10:
                                target_start_index = 5
                                target_num_frames = 5
                            else:
                                target_start_index = 0
                                target_num_frames = min(5, clip_length)
                                
                            fake_out_sliced_dI = extract_frames_for_loss(fake_out.detach(), opt.batch_size, clip_length, target_num_frames, target_start_index)
                            source_clip_sliced_dI = extract_frames_for_loss(source_clip, opt.batch_size, clip_length, target_num_frames, target_start_index)
                            
                            _, pred_fake_dI = net_dI(fake_out_sliced_dI)
                            loss_dI_fake = criterionGAN(pred_fake_dI, False)
                            _, pred_real_dI = net_dI(source_clip_sliced_dI)
                            loss_dI_real = criterionGAN(pred_real_dI, True)

                            fake_weight_i = 0.5#float(loss_dI_fake)#0.5
                            real_weight_i = 0.5#float(loss_dI_real)#0.5
                            
                            loss_dI = (fake_weight_i * loss_dI_fake + real_weight_i * loss_dI_real) / (real_weight_i + fake_weight_i)

                        scaler_dI.scale(loss_dI).backward()
                        scaler_dI.step(optimizer_dI)
                        scaler_dI.update()

                        # (2) Update DV network - extract 5 frames from clip_length for GV loss
                        with autocast():
                            optimizer_dV.zero_grad()
                            clip_length = train_data.clip_length
                            
                            # Use frames 6-10 (indices 5-9)
                            if clip_length >= 10:
                                target_start_index = 5
                            else:
                                target_start_index = 0
                                
                            condition_fake_dV = extract_gv_frames(fake_out.detach(), opt.batch_size, clip_length, gv_num_frames=5, start_index=target_start_index)
                            _, pred_fake_dV = net_dV(condition_fake_dV)
                            loss_dV_fake = criterionGAN(pred_fake_dV, False)
                            condition_real_dV = extract_gv_frames(source_clip, opt.batch_size, clip_length, gv_num_frames=5, start_index=target_start_index)
                            _, pred_real_dV = net_dV(condition_real_dV)
                            loss_dV_real = criterionGAN(pred_real_dV, True)

                            fake_weight_v = 0.5#float(loss_dV_fake)#0.5
                            real_weight_v = 0.5#float(loss_dV_real)#0.5
                            
                            loss_dV = (fake_weight_v * loss_dV_fake + real_weight_v * loss_dV_real) / (real_weight_v + fake_weight_v)
                        scaler_dV.scale(loss_dV).backward()
                        scaler_dV.step(optimizer_dV)
                        scaler_dV.update()
                    
                    # (3) Update DINet (Generator)
                        # (3) Update DINet (Generator)
                    optimizer_g.zero_grad()
                    with autocast():
                        clip_length = train_data.clip_length
                        
                        # Prepare sliced inputs for standard losses (using frames 6-10 / indices 5-9)
                        if clip_length >= 10:
                            target_start_index = 5
                            target_num_frames = 5
                        else:
                            target_start_index = 0
                            target_num_frames = min(5, clip_length)

                        # Slice Tensors: [B*T, C, H, W] -> [B*5, C, H, W]
                        fake_out_sliced = extract_frames_for_loss(fake_out, opt.batch_size, clip_length, target_num_frames, target_start_index)
                        source_clip_sliced = extract_frames_for_loss(source_clip, opt.batch_size, clip_length, target_num_frames, target_start_index)
                        
                        # Perception Loss
                        loss_g_perception = 0
                        
                        source_clip_lpips = source_clip_sliced * 2 - 1
                        fake_out_lpips = fake_out_sliced * 2 - 1
                        loss_g_perception += net_lpips(source_clip_lpips, fake_out_lpips).mean() * opt.lamb_perception

                        # Sync Loss
                        # Correctly slice fake_out to 5 frames for SyncNet [B, 15, H, W]
                        # Use frames 6-10 (indices 5-9)
                        fake_out_5f_gv = extract_gv_frames(fake_out, opt.batch_size, clip_length, gv_num_frames=5, start_index=target_start_index)
                        
                        deep_speech_5f_slice = deep_speech_full # Placeholder if we can't slice safely
                        # deep_speech_full is [B, 29, T]. Slice the last dimension (Time).
                        deep_speech_slice = deep_speech_full[:, :, 5:(5+9)] # Heuristic slice for indices 5-9 (Length 9)
                        
                        fake_out_clip_mouth = fake_out_5f_gv[:, :, train_data.radius:train_data.radius + train_data.mouth_region_size, train_data.radius_1_4:train_data.radius_1_4 + train_data.mouth_region_size]
                        
                        sync_score = net_lipsync(fake_out_clip_mouth, deep_speech_slice)
                        loss_sync = criterionMSE(sync_score, real_tensor.expand_as(sync_score)) * opt.lamb_syncnet_perception

                        l1_loss = criterionL1(fake_out_sliced, source_clip_sliced)

                        source_clip_5f = extract_gv_frames(source_clip, opt.batch_size, clip_length, gv_num_frames=5, start_index=target_start_index)
                            
                        source_clip_mouth = source_clip_5f[:, :, train_data.radius:train_data.radius + train_data.mouth_region_size, train_data.radius_1_4:train_data.radius_1_4 + train_data.mouth_region_size]

                        loss_mouth_l1 = criterionL1(fake_out_clip_mouth, source_clip_mouth)

                        # TREPA Loss for temporal consistency (only on rank 0)
                        loss_trepa = torch.tensor(0.0).to(device)
                        if trepa_loss_fn is not None and opt.use_trepa:
                            # Reshape frames to video format: [batch*frames, C, H, W] -> [batch, C, frames, H, W]
                            fake_video = reshape_for_trepa(fake_out, opt.batch_size, clip_length)
                            real_video = reshape_for_trepa(source_clip, opt.batch_size, clip_length)
                            loss_trepa = trepa_loss_fn(fake_video, real_video) * opt.lamb_trepa

                        if opt.warm_up_phase:
                            loss_g = loss_g_perception + loss_sync + loss_trepa
                            loss_g_dI = torch.tensor(0.0).to(device)
                            loss_g_dV = torch.tensor(0.0).to(device)
                        else:
                            # Frames 6-10 (Indices 5-9)
                            if clip_length >= 10:
                                target_start_index = 5
                                target_num_frames = 5
                            else:
                                target_start_index = 0
                                target_num_frames = min(5, clip_length)
                                
                            fake_out_sliced_dI = extract_frames_for_loss(fake_out, opt.batch_size, clip_length, target_num_frames, target_start_index)
                            _, pred_fake_dI = net_dI(fake_out_sliced_dI)
                            
                            # Extract 5 frames (6-10) from clip_length for GV loss
                            condition_fake_dV = extract_gv_frames(fake_out, opt.batch_size, clip_length, gv_num_frames=5, start_index=target_start_index)
                            _, pred_fake_dV = net_dV(condition_fake_dV)
                            loss_g_dI = criterionGAN(pred_fake_dI, True)
                            loss_g_dV = criterionGAN(pred_fake_dV, True)
                            if iteration % 2 == 0:
                                loss_g = 0.5 * loss_g_perception + loss_g_dI + loss_g_dV + loss_sync + 0.05 * loss_mouth_l1 + loss_trepa
                            else:
                                loss_g = loss_g_perception + loss_g_dI + loss_g_dV + 0.5 * loss_sync + 0.05 * loss_mouth_l1 + loss_trepa

                    scaler_g.scale(loss_g).backward()
                    scaler_g.step(optimizer_g)
                    scaler_g.update()

                    if rank == 0:
                        print(
                            "===> Epoch[{}]({}/{}): L1: {:.4f} DI: {:.4f} GI: {:.4f} DV: {:.4f} GV: {:.4f} Perc: {:.4f} Sync: {:.4f} TREPA: {:.7f} lr: {:.7f}".format(
                                epoch, iteration + 1, len(training_data_loader), float(l1_loss), float(loss_dI), 
                                float(loss_g_dI), float(loss_dV), float(loss_g_dV), float(loss_g_perception), 
                                float(loss_sync), float(loss_trepa), optimizer_g.param_groups[0]['lr']))
                    
                    # ============================================================================
                    # Graceful Exit Logic
                    # ============================================================================
                    # Check if the current iteration has reached the specified maximum
                    # Iteration is 0-indexed, so we check against max_iterations - 1
                    if iteration >= max_iterations - 1:# or float(loss_g_perception) < 0.85:
                        if rank == 0:                            
                            pt_name = 'netG_model_epoch_{}_source_ft.pt'.format(opt.focus_video_name)
                            pt_out_path = os.path.join(opt.result_path, pt_name)

                            print("---> Generating JIT traced model...")
                            # 1. Get the underlying model (unwrap DataParallel)
                            trace_model = net_g.module
                            
                            # 2. Switch to Eval mode (Critical for BatchNorm/Dropout)
                            was_training = trace_model.training # Store original state
                            trace_model.eval()

                            # 3. Create Dummy Inputs (Ensure they are on the same device as the model)
                            # We use the device from the model parameters to be safe
                            device = next(trace_model.parameters()).device
                            
                            source_crop = torch.randn(1, 3, 416, 320).to(device)
                            ref_img = torch.randn(1, 15, 416, 320).to(device)
                            deepspeech = torch.randn(1, 29, 5).to(device)
                            
                            dinet_inputs = (source_crop, ref_img, deepspeech)

                            # 4. Trace and Save
                            # We use no_grad to ensure we don't track gradients during the trace forward pass
                            with torch.no_grad():
                                traced_model = torch.jit.trace(trace_model, dinet_inputs)
                                traced_model.save(pt_out_path)
                            print(f"---> TorchScript model saved to {pt_out_path}")

                        # Set the exit signal to 1 on rank 0
                        should_exit_training[0] = 1
                except Exception as e:
                    if rank == 0:
                        print(f"Error in iteration {iteration}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                    # Set exit signal to ensure all processes stop
                    should_exit_training[0] = 1
                
                # Broadcast the exit signal from rank 0 to all other processes
                dist.broadcast(should_exit_training, src=0)
                
                # If the signal is received, break from the iteration loop
                if should_exit_training.item() == 1:
                    break
            
            # Synchronize before updating learning rates or exiting the epoch
            dist.barrier()
            
            # If exit signal was received, break from the epoch loop as well
            if should_exit_training[0] == 1:
                if rank == 0:
                    print("---> Training stopped gracefully by exit signal.")
                break
            
            update_learning_rate(net_g_scheduler, optimizer_g)
            update_learning_rate(net_dI_scheduler, optimizer_dI)
            update_learning_rate(net_dV_scheduler, optimizer_dV)
        
        # Final cleanup
        dist.barrier()
        
    finally:
        # CRITICAL: Clean up GPU memory before exiting
        cleanup_gpu_memory(rank, models, optimizers, schedulers, training_data_loader)
        cleanup_ddp()


def dinet_fine_tuning(opt, max_iterations):
    """
    Main entry point for starting the training process.
    
    This function sets up and spawns the distributed training processes.
    It can be called from external scripts.

    Args:
        opt: An object containing training options/configuration.
        max_iterations (int): The number of iterations to run before stopping.
    """
    # Get number of available GPUs
    world_size = torch.cuda.device_count()
    
    if world_size < 2:
        print("Warning: Only 1 GPU detected. Running in single-GPU mode.")
        master_port = find_free_port()
        # Call the train function directly for a single GPU
        train(0, 1, opt, master_port, max_iterations)
    else:
        # Ensure batch_size is divisible by number of GPUs for stable DDP
        if opt.batch_size % world_size != 0:
            adjusted_batch_size = (opt.batch_size // world_size) * world_size
            if adjusted_batch_size == 0:
                raise ValueError(f"Batch size ({opt.batch_size}) is too small for the number of GPUs ({world_size}).")
            print(f"Adjusting batch_size from {opt.batch_size} to {adjusted_batch_size} for {world_size} GPUs")
            opt.batch_size = adjusted_batch_size
        
        # Find a free port before spawning processes
        master_port = find_free_port()
        print(f"Using port {master_port} for distributed training on {world_size} GPUs.")
        
        # Spawn a training process for each GPU
        mp.spawn(train, 
                 args=(world_size, opt, master_port, max_iterations), 
                 nprocs=world_size, 
                 join=True)
    
    # Additional cleanup after all processes have finished
    print("\n" + "=" * 80)
    print("Performing final GPU memory cleanup...")
    print("=" * 80)
    gc.collect()
    torch.cuda.empty_cache()
    print("Training complete. GPU memory released.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    """
    Parses arguments and initiates the training process.
    """
    # Load base configuration
    opt_parser = DINetTrainingOptions()
    opt = opt_parser.parse_args()

    # Call the main training method
    try:
        if opt.max_iterations <= 0:
            raise ValueError("--max_iterations must be a positive integer.")
        dinet_fine_tuning(opt, opt.max_iterations)
    except Exception as e:
        print(f"An error occurred during training setup: {e}")