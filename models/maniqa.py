import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from timm.models.vision_transformer import Block
from models.swin import SwinTransformer
from torch import nn
from einops import rearrange


class TextureEnhancementStem(nn.Module):
    """Shallow convolutional stem tailored for SEM grayscale imagery.

    The stem enhances edge and texture responses before feeding them to
    the Vision Transformer backbone and generates a compact texture prior
    that will be fused with transformer features.
    """

    def __init__(self, in_chans=1, out_chans=3, texture_channels=16):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.texture_channels = texture_channels

        self.conv1 = nn.Conv2d(in_chans, 16, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm2d(16, affine=True)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm2d(32, affine=True)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.norm3 = nn.InstanceNorm2d(32, affine=True)

        self.enhance_proj = nn.Conv2d(32 + 2, out_chans, kernel_size=1)
        self.texture_proj = nn.Conv2d(32 + 2, texture_channels, kernel_size=1)

        sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        sobel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor):
        if x.shape[1] != self.in_chans:
            raise ValueError(f"TextureEnhancementStem expects {self.in_chans} input channel(s), "
                             f"but received tensor with shape {x.shape}")

        feat = F.relu(self.norm1(self.conv1(x)))
        feat = F.relu(self.norm2(self.conv2(feat)))
        feat = F.relu(self.norm3(self.conv3(feat)))

        sobel_x = F.conv2d(x, self.sobel_x, padding=1)
        sobel_y = F.conv2d(x, self.sobel_y, padding=1)
        gradient_mag = torch.sqrt(sobel_x ** 2 + sobel_y ** 2 + 1e-6)
        laplacian = F.conv2d(x, self.laplacian, padding=1).abs()

        texture_stack = torch.cat([feat, gradient_mag, laplacian], dim=1)
        enhanced = torch.sigmoid(self.enhance_proj(texture_stack))
        texture_prior = self.texture_proj(texture_stack)

        return enhanced, texture_prior


class MorphologyAwareAttention(nn.Module):
    """Morphology-aware attention module for SEM feature refinement."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels

        kernel_0 = torch.tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=torch.float32)
        kernel_45 = torch.tensor([[0, -1, -1], [1, 0, -1], [1, 1, 0]], dtype=torch.float32)
        kernel_90 = torch.tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=torch.float32)
        kernel_135 = torch.tensor([[1, 1, 0], [1, 0, -1], [0, -1, -1]], dtype=torch.float32)
        self.register_buffer("dir_kernels", torch.stack([kernel_0, kernel_45, kernel_90, kernel_135]).view(4, 1, 3, 3))

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        hidden = max(8, channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        prior = x.mean(dim=1, keepdim=True)
        orientation = F.conv2d(prior, self.dir_kernels, padding=1).abs()
        orientation = orientation.mean(dim=1, keepdim=True)
        local_mean = F.avg_pool2d(prior, kernel_size=3, stride=1, padding=1)
        contrast = F.avg_pool2d((prior - local_mean) ** 2, kernel_size=3, stride=1, padding=1)

        spatial_prior = torch.cat([orientation, contrast], dim=1)
        spatial_attention = self.spatial_conv(spatial_prior)

        channel_stat = F.adaptive_avg_pool2d(x * spatial_attention, 1).view(b, c)
        channel_attention = self.channel_mlp(channel_stat).view(b, c, 1, 1)

        return x * spatial_attention * channel_attention + x


class InformationWeightBranch(nn.Module):
    """Weight branch that leverages information-theoretic statistics."""

    def __init__(self, in_features, num_outputs=1, reduction=4, drop=0.1):
        super().__init__()
        hidden = max(8, in_features // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, num_outputs)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, HW, C]
        p = torch.softmax(x, dim=-1)
        entropy = (-p * torch.log(p + 1e-8)).sum(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        energy = (x ** 2).mean(dim=-1, keepdim=True)
        magnitude = x.abs().mean(dim=-1, keepdim=True)
        stats = torch.cat([entropy, variance, energy, magnitude], dim=-1)
        weights = self.mlp(stats)
        return torch.softmax(weights, dim=1)


class TABlock(nn.Module):
    def __init__(self, dim, drop=0.1):
        super().__init__()
        self.c_q = nn.Linear(dim, dim)
        self.c_k = nn.Linear(dim, dim)
        self.c_v = nn.Linear(dim, dim)
        self.norm_fact = dim ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x):
        _x = x
        B, C, N = x.shape
        q = self.c_q(x)
        k = self.c_k(x)
        v = self.c_v(x)

        attn = q @ k.transpose(-2, -1) * self.norm_fact
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, C, N)
        x = self.proj_drop(x)
        x = x + _x
        return x


class SaveOutput:
    def __init__(self):
        self.outputs = []
    
    def __call__(self, module, module_in, module_out):
        self.outputs.append(module_out)
    
    def clear(self):
        self.outputs = []


class MANIQA(nn.Module):
    def __init__(self, embed_dim=72, num_outputs=1, patch_size=8, drop=0.1,
                    depths=[2, 2], window_size=4, dim_mlp=768, num_heads=[4, 4],
                    img_size=224, num_tab=2, scale=0.8, texture_channels=16, **kwargs):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.input_size = img_size // patch_size
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)

        self.texture_channels = texture_channels
        self.texture_stem = TextureEnhancementStem(in_chans=1, out_chans=3, texture_channels=texture_channels)

        self.vit = timm.create_model('vit_base_patch8_224', pretrained=True)
        self.save_output = SaveOutput()
        hook_handles = []
        for layer in self.vit.modules():
            if isinstance(layer, Block):
                handle = layer.register_forward_hook(self.save_output)
                hook_handles.append(handle)

        self.tablock1 = nn.ModuleList()
        for i in range(num_tab):
            tab = TABlock(self.input_size ** 2)
            self.tablock1.append(tab)

        self.texture_fusion_channels = texture_channels * 3
        self.conv1 = nn.Conv2d(embed_dim * 4 + self.texture_fusion_channels, embed_dim, 1, 1, 0)
        self.swintransformer1 = SwinTransformer(
            patches_resolution=self.patches_resolution,
            depths=depths,
            num_heads=num_heads,
            embed_dim=embed_dim,
            window_size=window_size,
            dim_mlp=dim_mlp,
            scale=scale
        )
        self.morph_attn1 = MorphologyAwareAttention(embed_dim)

        self.tablock2 = nn.ModuleList()
        for i in range(num_tab):
            tab = TABlock(self.input_size ** 2)
            self.tablock2.append(tab)

        self.conv2 = nn.Conv2d(embed_dim, embed_dim // 2, 1, 1, 0)
        self.swintransformer2 = SwinTransformer(
            patches_resolution=self.patches_resolution,
            depths=depths,
            num_heads=num_heads,
            embed_dim=embed_dim // 2,
            window_size=window_size,
            dim_mlp=dim_mlp,
            scale=scale
        )
        self.morph_attn2 = MorphologyAwareAttention(embed_dim // 2)

        self.fc_score = nn.Sequential(
            nn.Linear(embed_dim // 2, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim // 2, num_outputs),
            nn.ReLU()
        )
        self.weight_branch = InformationWeightBranch(embed_dim // 2, num_outputs=num_outputs, drop=drop)
    
    def extract_feature(self, save_output):
        x6 = save_output.outputs[6][:, 1:]
        x7 = save_output.outputs[7][:, 1:]
        x8 = save_output.outputs[8][:, 1:]
        x9 = save_output.outputs[9][:, 1:]
        x = torch.cat((x6, x7, x8, x9), dim=2)
        return x

    def forward(self, x):
        if x.shape[1] == 1:
            enhanced, texture_prior = self.texture_stem(x)
            vit_input = enhanced
        else:
            grayscale = x.mean(dim=1, keepdim=True)
            enhanced, texture_prior = self.texture_stem(grayscale)
            vit_input = x + enhanced

        _ = self.vit(vit_input)
        x = self.extract_feature(self.save_output)
        self.save_output.outputs.clear()

        # stage 1
        x = rearrange(x, 'b (h w) c -> b c (h w)', h=self.input_size, w=self.input_size)
        for tab in self.tablock1:
            x = tab(x)
        x = rearrange(x, 'b c (h w) -> b c h w', h=self.input_size, w=self.input_size)
        texture_pyramid = [texture_prior,
                           F.avg_pool2d(texture_prior, kernel_size=2, stride=2),
                           F.avg_pool2d(texture_prior, kernel_size=4, stride=4)]
        texture_pyramid = [F.interpolate(level, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
                           for level in texture_pyramid]
        texture_feature = torch.cat(texture_pyramid, dim=1)
        x = torch.cat([x, texture_feature], dim=1)
        x = self.conv1(x)
        x = self.swintransformer1(x)
        x = self.morph_attn1(x)

        # stage2
        x = rearrange(x, 'b c h w -> b c (h w)', h=self.input_size, w=self.input_size)
        for tab in self.tablock2:
            x = tab(x)
        x = rearrange(x, 'b c (h w) -> b c h w', h=self.input_size, w=self.input_size)
        x = self.conv2(x)
        x = self.swintransformer2(x)
        x = self.morph_attn2(x)

        x = rearrange(x, 'b c h w -> b (h w) c', h=self.input_size, w=self.input_size)
        score_map = self.fc_score(x)
        weight_map = self.weight_branch(x)
        weighted_score = (score_map * weight_map).sum(dim=1)
        weight_norm = weight_map.sum(dim=1).clamp_min(1e-6)
        final_score = weighted_score / weight_norm
        return final_score.squeeze(-1)
