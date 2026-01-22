import torch
from torch import nn
import torch.nn.functional as F
import math
import cv2
import numpy as np
from sync_batchnorm import SynchronizedBatchNorm2d as BatchNorm2d
from sync_batchnorm import SynchronizedBatchNorm1d as BatchNorm1d

def make_coordinate_grid_3d(spatial_size, type):
    '''
        generate 3D coordinate grid
    '''
    d, h, w = spatial_size
    x = torch.arange(w).type(type)
    y = torch.arange(h).type(type)
    z = torch.arange(d).type(type)
    x = (2 * (x / (w - 1)) - 1)
    y = (2 * (y / (h - 1)) - 1)
    z = (2 * (z / (d - 1)) - 1)
    yy = y.view(1,-1, 1).repeat(d,1, w)
    xx = x.view(1,1, -1).repeat(d,h, 1)
    zz = z.view(-1,1,1).repeat(1,h,w)
    meshed = torch.cat([xx.unsqueeze_(3), yy.unsqueeze_(3)], 3)
    return meshed,zz

class ResBlock1d(nn.Module):
    '''Basic block
    '''
    def __init__(self, in_features,out_features, kernel_size, padding):
        super(ResBlock1d, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=in_features, kernel_size=kernel_size,
                               padding=padding)
        self.conv2 = nn.Conv1d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                               padding=padding)
        if out_features != in_features:
            self.channel_conv = nn.Conv1d(in_features,out_features,1)
        self.norm1 = BatchNorm1d(in_features)
        self.norm2 = BatchNorm1d(in_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.in_features != self.out_features:
            out += self.channel_conv(x)
        else:
            out += x
        return out

class ResBlock2d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features,out_features, kernel_size, padding):
        super(ResBlock2d, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.conv1 = nn.Conv2d(in_channels=in_features, out_channels=in_features, kernel_size=kernel_size,
                               padding=padding)
        self.conv2 = nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                               padding=padding)
        if out_features != in_features:
            self.channel_conv = nn.Conv2d(in_features,out_features,1)
        self.norm1 = BatchNorm2d(in_features)
        self.norm2 = BatchNorm2d(in_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.in_features != self.out_features:
            out += self.channel_conv(x)
        else:
            out += x
        return out

class UpBlock2d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super(UpBlock2d, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                              padding=padding)
        self.norm = BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        #FF -> out = F.interpolate(x, scale_factor=2)
        out = F.interpolate(x, scale_factor=2, mode='nearest', antialias=False)
        out = self.conv(out)
        out = self.norm(out)
        out = F.relu(out)
        return out

class DownBlock1d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features, out_features, kernel_size, padding):
        super(DownBlock1d, self).__init__()
        self.conv = nn.Conv1d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                              padding=padding,stride=2)
        self.norm = BatchNorm1d(out_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out

class DownBlock2d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features, out_features, kernel_size=3, padding=1, stride=2):
        super(DownBlock2d, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=kernel_size,
                              padding=padding, stride=stride)
        self.norm = BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out

class SameBlock1d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features, out_features,  kernel_size, padding):
        super(SameBlock1d, self).__init__()
        self.conv = nn.Conv1d(in_channels=in_features, out_channels=out_features,
                              kernel_size=kernel_size, padding=padding)
        self.norm = BatchNorm1d(out_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out

class SameBlock2d(nn.Module):
    '''
            basic block
    '''
    def __init__(self, in_features, out_features,  kernel_size=3, padding=1):
        super(SameBlock2d, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_features, out_channels=out_features,
                              kernel_size=kernel_size, padding=padding)
        self.norm = BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out

import torch
from torch import nn
import torch.nn.functional as F

# You will still need this helper function from the original file
def make_coordinate_grid_3d(spatial_size, type):
    '''
        generate 3D coordinate grid
    '''
    d, h, w = spatial_size
    x = torch.arange(w).type(type)
    y = torch.arange(h).type(type)
    z = torch.arange(d).type(type)
    x = (2 * (x / (w - 1)) - 1)
    y = (2 * (y / (h - 1)) - 1)
    z = (2 * (z / (d - 1)) - 1)
    yy = y.view(1,-1, 1).repeat(d,1, w)
    xx = x.view(1,1, -1).repeat(d,h, 1)
    zz = z.view(-1,1,1).repeat(1,h,w)
    # Return only the xy grid, which is what we need for 2D warping
    meshed = torch.cat([xx.unsqueeze_(3), yy.unsqueeze_(3)], 3)
    return meshed, zz

import math # Needed for log2 calculation

# You still need make_coordinate_grid_3d from the original file
# (Its implementation is correct and doesn't need to change)

class AdaAT_DeformationField(nn.Module):
    """
    AdaAT operator using a robust deformation field generator.
    
    This version uses a flexible upsampling strategy (F.interpolate) to ensure
    the generated deformation field precisely matches the spatial dimensions of the
    input feature map, even if they are non-square or not powers of two.
    """
    def __init__(self, para_ch, feature_ch, feature_spatial_size):
        super(AdaAT_DeformationField, self).__init__()
        self.feature_ch = feature_ch
        self.feature_h, self.feature_w = feature_spatial_size

        # A small generator network to create the deformation field
        self.initial_layer = nn.Sequential(
            nn.Linear(para_ch, 512),
            nn.ReLU(inplace=True),
            # Project to a size that can be reshaped into a small 4x4 spatial map
            nn.Linear(512, 256 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        # A series of upsampling blocks. Each block doubles the resolution.
        # This is more robust than a single Sequential module.
        self.upsampling_blocks = nn.ModuleList([
            # Block 1: 4x4 -> 8x8
            nn.Sequential(
                nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True)
            ),
            # Block 2: 8x8 -> 16x16
            nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True)
            ),
            # Block 3: 16x16 -> 32x32
            nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True)
            )
        ])
        
        # Final convolution to generate the (dx, dy) fields for each channel
        # The output channel count is feature_ch * 2
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, self.feature_ch * 2, kernel_size=3, padding=1),
            nn.Tanh() # Constrain offsets to [-1, 1] for stability
        )

    def forward(self, feature_map, para_code):
        batch_size, channels, h, w = feature_map.shape
        
        # --- 1. Generate the dense deformation field ---
        
        # Pass through linear layers and reshape to a small spatial map
        out = self.initial_layer(para_code)
        out = out.view(batch_size, 256, 4, 4)

        # Sequentially apply upsampling blocks
        for block in self.upsampling_blocks:
            out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
            out = block(out)
        
        # At this point, `out` is 32x32. We now resize it to the exact target size.
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)

        # Apply final convolution to get the deformation field
        deformation_field = self.final_conv(out)
        # The output shape is now guaranteed to be [B, C*2, H, W]

        # --- The rest of the logic is now guaranteed to work ---

        # 2. Reshape the field for grid_sample
        deformation_field = deformation_field.view(batch_size, self.feature_ch, 2, h, w)
        deformation_field = deformation_field.permute(0, 1, 3, 4, 2) # [B, C, H, W, 2]

        # 3. Create a base identity coordinate grid
        identity_grid, _ = make_coordinate_grid_3d((self.feature_ch, h, w), feature_map.type())
        identity_grid = identity_grid.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)

        # 4. Create the final transformation grid by adding the offsets
        final_grid = identity_grid + deformation_field

        # 5. Resample the feature map using the new grid (ONNX-compatible trick)
        grid = final_grid.view(batch_size * self.feature_ch, h, w, 2)
        fm = feature_map.view(batch_size * self.feature_ch, 1, h, w)

        trans_feature = F.grid_sample(fm, grid, align_corners=False)
        trans_feature = trans_feature.view(batch_size, self.feature_ch, h, w)

        return trans_feature

class DINet(nn.Module):
    def __init__(self, source_channel,ref_channel,audio_channel):
        super(DINet, self).__init__()
        self.source_in_conv = nn.Sequential(
            SameBlock2d(source_channel,64,kernel_size=7, padding=3),
            DownBlock2d(64, 128, kernel_size=3, padding=1),
            DownBlock2d(128,256,kernel_size=3, padding=1)
        )
        self.ref_in_conv = nn.Sequential(
            SameBlock2d(ref_channel, 64, kernel_size=7, padding=3),
            DownBlock2d(64, 128, kernel_size=3, padding=1),
            DownBlock2d(128, 256, kernel_size=3, padding=1),
        )
        self.trans_conv = nn.Sequential(
            # 20 →10
            SameBlock2d(512, 128, kernel_size=3, padding=1),
            SameBlock2d(128, 128, kernel_size=11, padding=5),
            SameBlock2d(128, 128, kernel_size=11, padding=5),
            DownBlock2d(128, 128, kernel_size=3, padding=1),
            # 10 →5
            SameBlock2d(128, 128, kernel_size=7, padding=3),
            SameBlock2d(128, 128, kernel_size=7, padding=3),
            DownBlock2d(128, 128, kernel_size=3, padding=1),
            # 5 →3
            SameBlock2d(128, 128, kernel_size=3, padding=1),
            DownBlock2d(128, 128, kernel_size=3, padding=1),
            # 3 →2
            SameBlock2d(128, 128, kernel_size=3, padding=1),
            DownBlock2d(128, 128, kernel_size=3, padding=1),

        )

        self.audio_encoder = nn.Sequential(
            SameBlock1d(audio_channel, 128, kernel_size=5, padding=2),
            ResBlock1d(128, 128, 3, 1),
            DownBlock1d(128, 128, 3, 1),
            ResBlock1d(128, 128, 3, 1),
            DownBlock1d(128, 128, 3, 1),
            SameBlock1d(128, 128, kernel_size=3, padding=1)
        )

        appearance_conv_list = []
        for i in range(2):
            appearance_conv_list.append(
                nn.Sequential(
                    ResBlock2d(256, 256, 3, 1),
                    ResBlock2d(256, 256, 3, 1),
                    ResBlock2d(256, 256, 3, 1),
                    ResBlock2d(256, 256, 3, 1),
                )
            )
        self.appearance_conv_list = nn.ModuleList(appearance_conv_list)
        #self.adaAT = AdaAT(256, 256)

        feature_map_height = 64 
        feature_map_width = 64 # Assuming square, but can be different
        self.adaAT = AdaAT_DeformationField(
            para_ch=256, 
            feature_ch=256, 
            feature_spatial_size=(feature_map_height, feature_map_width)
        )

        self.out_conv = nn.Sequential(
            SameBlock2d(512, 128, kernel_size=3, padding=1),
            UpBlock2d(128,128,kernel_size=3, padding=1),
            ResBlock2d(128, 128, 3, 1),
            UpBlock2d(128, 128, kernel_size=3, padding=1),
            nn.Conv2d(128, 3, kernel_size=(7, 7), padding=(3, 3)),
            nn.Sigmoid()
        )
        self.global_avg2d = nn.AdaptiveAvgPool2d(1)
        self.global_avg1d = nn.AdaptiveAvgPool1d(1)
        #self.global_avg2d = nn.AdaptiveMaxPool2d(1)
        #self.global_avg1d = nn.AdaptiveMaxPool1d(1)
        '''
        for param in self.audio_encoder.parameters():
            param.requires_grad = False
        
        for param in self.source_in_conv[:-2].parameters():
            param.requires_grad = False

        for param in self.ref_in_conv[:-2].parameters():
            param.requires_grad = False

        for param in self.trans_conv[:-3].parameters():
            param.requires_grad = False

        for param in self.out_conv[:-3].parameters():
            param.requires_grad = False

        for param in self.appearance_conv_list[0][:-2].parameters():
            param.requires_grad = False

        for param in self.appearance_conv_list[1][:-2].parameters():
            param.requires_grad = False
        '''
        #self.audio_encoder.eval()


    def forward(self, source_img,ref_img,audio_feature):
        ## source image encoder
        source_in_feature = self.source_in_conv(source_img)
        ## reference image encoder
        ref_in_feature = self.ref_in_conv(ref_img)
        ## alignment encoder
        img_para = self.trans_conv(torch.cat([source_in_feature,ref_in_feature],1))
        img_para = self.global_avg2d(img_para).squeeze(3).squeeze(2)
        ## audio encoder

        audio_para = self.audio_encoder(audio_feature)
        audio_para = self.global_avg1d(audio_para).squeeze(2)
        ## concat alignment feature and audio feature
        trans_para = torch.cat([img_para,audio_para],1)
        ## use AdaAT do spatial deformation on reference feature maps
        ref_trans_feature = self.appearance_conv_list[0](ref_in_feature)
        ref_trans_feature = self.adaAT(ref_trans_feature, trans_para)
        
        ref_trans_feature = self.appearance_conv_list[1](ref_trans_feature)
        ## feature decoder
        merge_feature = torch.cat([source_in_feature,ref_trans_feature],1)
        out = self.out_conv(merge_feature)
        return out
