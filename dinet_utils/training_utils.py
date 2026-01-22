import torch
import torch.nn as nn

from torch.optim import lr_scheduler

import torch
import torch.nn as nn
import torch.autograd as autograd


def get_scheduler(optimizer, niter,niter_decay,lr_policy='lambda',lr_decay_iters=50):
    '''
     scheduler in training stage
    '''
    if lr_policy == 'lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch  - niter) / float(niter_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=lr_decay_iters, gamma=0.1)
    elif lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=niter, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', lr_policy)
    return scheduler

def update_learning_rate(scheduler, optimizer):
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    print('learning rate = %.7f' % lr)

class GANLoss(nn.Module):
    def __init__(self, use_lsgan=True, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        if use_lsgan:
            self.loss = nn.MSELoss()
        else:
            self.loss = nn.BCEWithLogitsLoss()

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def forward(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        return self.loss(input, target_tensor)

class WGANGPLoss(nn.Module):
    """
    WGAN-GP Loss implementation (clean version without mixed precision)
    """
    def __init__(self, lambda_gp=10.0):
        super(WGANGPLoss, self).__init__()
        self.lambda_gp = lambda_gp
    
    def compute_gradient_penalty(self, discriminator, real_samples, fake_samples):
        """
        Compute gradient penalty for WGAN-GP
        """
        # Get batch size
        batch_size = real_samples.size(0)
        
        # Generate random interpolation factors
        alpha = torch.rand(batch_size, 1, 1, 1).to(real_samples.device)
        alpha = alpha.expand_as(real_samples)
        
        # Create interpolated samples
        interpolated = alpha * real_samples + (1 - alpha) * fake_samples
        interpolated.requires_grad_(True)
        
        # Get discriminator output for interpolated samples
        _, interpolated_output = discriminator(interpolated)
        
        # Compute gradients
        gradients = autograd.grad(
            outputs=interpolated_output,
            inputs=interpolated,
            grad_outputs=torch.ones_like(interpolated_output),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Compute gradient penalty
        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def discriminator_loss(self, discriminator, real_samples, fake_samples):
        """
        Compute WGAN-GP discriminator loss
        """
        # Get discriminator outputs
        _, real_output = discriminator(real_samples)
        _, fake_output = discriminator(fake_samples)
        
        # Wasserstein distance: E[D(real)] - E[D(fake)]
        wasserstein_distance = real_output.mean() - fake_output.mean()
        
        # Gradient penalty
        gradient_penalty = self.compute_gradient_penalty(discriminator, real_samples, fake_samples)
        
        # Total discriminator loss (we want to maximize Wasserstein distance, so minimize negative)
        discriminator_loss = -wasserstein_distance + self.lambda_gp * gradient_penalty
        
        return discriminator_loss, wasserstein_distance, gradient_penalty
    
    def generator_loss(self, discriminator, fake_samples):
        """
        Compute WGAN-GP generator loss
        """
        _, fake_output = discriminator(fake_samples)
        # Generator wants to maximize D(fake), so minimize -D(fake)
        generator_loss = -fake_output.mean()
        return generator_loss


import torch
import torch.nn as nn
import torch.autograd as autograd
from torch.optim import lr_scheduler
import random
import numpy as np


def get_scheduler(optimizer, niter,niter_decay,lr_policy='lambda',lr_decay_iters=50):
    '''
     scheduler in training stage
    '''
    if lr_policy == 'lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch  - niter) / float(niter_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=lr_decay_iters, gamma=0.1)
    elif lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=niter, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', lr_policy)
    return scheduler

def update_learning_rate(scheduler, optimizer):
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    print('learning rate = %.7f' % lr)


class EnhancedGANLoss(nn.Module):
    """
    Enhanced GAN Loss with multiple stability and convergence improvements
    """
    def __init__(self, 
                 loss_type='lsgan',  # 'lsgan', 'vanilla', 'hinge'
                 target_real_label=1.0, 
                 target_fake_label=0.0,
                 # Label smoothing
                 label_smoothing=True,
                 real_label_smooth=0.9,
                 fake_label_smooth=0.1,
                 # Noisy labels
                 noisy_labels=True,
                 noise_probability=0.05,
                 # R1 regularization
                 r1_regularization=True,
                 r1_lambda=10.0,
                 r1_interval=16,  # Apply R1 every N iterations
                 # Adaptive targets
                 adaptive_targets=True,
                 adapt_strength=0.1,
                 # Loss weighting
                 real_loss_weight=1.0,
                 fake_loss_weight=1.0):
        
        super(EnhancedGANLoss, self).__init__()
        
        # Basic settings
        self.loss_type = loss_type
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        
        # Label smoothing
        self.label_smoothing = label_smoothing
        self.real_label_smooth = real_label_smooth
        self.fake_label_smooth = fake_label_smooth
        
        # Noisy labels
        self.noisy_labels = noisy_labels
        self.noise_probability = noise_probability
        
        # R1 regularization
        self.r1_regularization = r1_regularization
        self.r1_lambda = r1_lambda
        self.r1_interval = r1_interval
        self.r1_counter = 0
        
        # Adaptive targets
        self.adaptive_targets = adaptive_targets
        self.adapt_strength = adapt_strength
        self.discriminator_accuracy = 0.5  # Running average
        
        # Loss weighting
        self.real_loss_weight = real_loss_weight
        self.fake_loss_weight = fake_loss_weight
        
        # Loss functions
        if loss_type == 'lsgan':
            self.loss_fn = nn.MSELoss()
        elif loss_type == 'vanilla':
            self.loss_fn = nn.BCEWithLogitsLoss()
        elif loss_type == 'hinge':
            self.loss_fn = None  # Custom implementation
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def get_target_tensor(self, input_tensor, target_is_real, apply_noise=True):
        """Get target tensor with optional smoothing and noise"""
        if target_is_real:
            if self.label_smoothing:
                target_value = self.real_label_smooth
            else:
                target_value = self.real_label
        else:
            if self.label_smoothing:
                target_value = self.fake_label_smooth
            else:
                target_value = self.fake_label
        
        # Apply adaptive adjustment
        if self.adaptive_targets:
            if target_is_real:
                # If discriminator is too confident, make real labels harder
                if self.discriminator_accuracy > 0.8:
                    target_value = max(0.7, target_value - self.adapt_strength)
            else:
                # If discriminator is too confident, make fake labels harder
                if self.discriminator_accuracy > 0.8:
                    target_value = min(0.3, target_value + self.adapt_strength)
        
        target_tensor = torch.full_like(input_tensor, target_value)
        
        # Apply label noise
        if self.noisy_labels and apply_noise and self.training:
            if random.random() < self.noise_probability:
                # Flip labels
                if target_is_real:
                    target_tensor.fill_(self.fake_label_smooth if self.label_smoothing else self.fake_label)
                else:
                    target_tensor.fill_(self.real_label_smooth if self.label_smoothing else self.real_label)
        
        return target_tensor

    def compute_r1_penalty(self, discriminator, real_samples):
        """Compute R1 gradient penalty on real samples"""
        if not self.r1_regularization:
            return torch.tensor(0.0, device=real_samples.device)
        
        # Only compute R1 every r1_interval iterations to save computation
        self.r1_counter += 1
        if self.r1_counter % self.r1_interval != 0:
            return torch.tensor(0.0, device=real_samples.device)
        
        real_samples.requires_grad_(True)
        _, real_output = discriminator(real_samples)
        
        # Compute gradients w.r.t. real samples
        gradients = autograd.grad(
            outputs=real_output.sum(),
            inputs=real_samples,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # R1 penalty: ||∇D(x)||²
        r1_penalty = gradients.pow(2).sum([1, 2, 3]).mean()
        
        return r1_penalty

    def hinge_loss(self, input_tensor, target_is_real):
        """Hinge loss implementation"""
        if target_is_real:
            return torch.relu(1.0 - input_tensor).mean()
        else:
            return torch.relu(1.0 + input_tensor).mean()

    def forward(self, input_tensor, target_is_real, weight=None):
        """
        Compute adversarial loss
        
        Args:
            input_tensor: Discriminator output
            target_is_real: Whether target should be real (True) or fake (False)
            weight: Optional per-sample weights
        """
        if self.loss_type == 'hinge':
            loss = self.hinge_loss(input_tensor, target_is_real)
        else:
            target_tensor = self.get_target_tensor(input_tensor, target_is_real)
            loss = self.loss_fn(input_tensor, target_tensor)
        
        # Apply loss weighting
        if target_is_real:
            loss = loss * self.real_loss_weight
        else:
            loss = loss * self.fake_loss_weight
        
        # Apply per-sample weights if provided
        if weight is not None:
            loss = loss * weight
        
        return loss

    def discriminator_loss(self, discriminator, real_samples, fake_samples, return_components=False):
        """
        Complete discriminator loss with R1 regularization
        
        Args:
            discriminator: Discriminator network
            real_samples: Real data samples
            fake_samples: Generated/fake samples
            return_components: Whether to return loss components separately
        """
        # Get discriminator outputs
        _, real_output = discriminator(real_samples)
        _, fake_output = discriminator(fake_samples.detach())  # Detach to avoid generator gradients
        
        # Compute adversarial losses
        real_loss = self.forward(real_output, True)
        fake_loss = self.forward(fake_output, False)
        
        # Update discriminator accuracy for adaptive targets
        if self.adaptive_targets:
            with torch.no_grad():
                real_acc = (real_output > 0).float().mean()
                fake_acc = (fake_output < 0).float().mean()
                current_acc = (real_acc + fake_acc) / 2
                # Exponential moving average
                self.discriminator_accuracy = 0.9 * self.discriminator_accuracy + 0.1 * current_acc.item()
        
        # Compute R1 regularization
        r1_penalty = self.compute_r1_penalty(discriminator, real_samples)
        
        # Total discriminator loss
        total_loss = (real_loss + fake_loss) * 0.5 + self.r1_lambda * r1_penalty
        
        if return_components:
            return total_loss, real_loss, fake_loss, r1_penalty
        return total_loss

    def generator_loss(self, discriminator, fake_samples):
        """
        Generator loss - wants discriminator to classify fakes as real
        """
        _, fake_output = discriminator(fake_samples)
        return self.forward(fake_output, True)  # Generator wants fake to be classified as real

    def update_settings(self, epoch, total_epochs):
        """
        Update loss settings based on training progress
        This can be called at the end of each epoch
        """
        progress = epoch / total_epochs
        
        # Reduce label smoothing as training progresses
        if self.label_smoothing and progress > 0.5:
            # Gradually increase target sharpness in later training
            self.real_label_smooth = min(0.95, 0.9 + 0.05 * (progress - 0.5) * 2)
            self.fake_label_smooth = max(0.05, 0.1 - 0.05 * (progress - 0.5) * 2)
        
        # Reduce noise probability in later training
        if self.noisy_labels and progress > 0.7:
            self.noise_probability = max(0.01, 0.05 * (1 - progress))


class FeatureMatchingLoss(nn.Module):
    """
    Feature matching loss to complement adversarial training
    Compares intermediate features from discriminator
    """
    def __init__(self, loss_weight=10.0):
        super(FeatureMatchingLoss, self).__init__()
        self.loss_weight = loss_weight
        self.l1_loss = nn.L1Loss()
    
    def forward(self, real_features, fake_features):
        """
        Args:
            real_features: List of intermediate features from real samples
            fake_features: List of intermediate features from fake samples
        """
        loss = 0
        for real_feat, fake_feat in zip(real_features, fake_features):
            loss += self.l1_loss(fake_feat, real_feat.detach())
        
        return loss * self.loss_weight
