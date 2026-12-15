from torch import nn
from torchvision.models.convnext import CNBlockConfig, LayerNorm2d, Conv2dNormActivation
from functools import partial
from torchvision.models.resnet import Bottleneck, BasicBlock, conv1x1
import torch
from torch.nn import functional as F
from LISA.models.utils import CNBlock, CNBlockConvnext
"""
TransformerAdapter: SAN-style side-adapter for SED intermediate features.

Mirrors the architecture of RegionwiseSideAdapterNetwork from:
  https://github.com/MendelXu/SAN/blob/main/san/model/side_adapter/side_adapter.py

The raw image is patchified by a timm ViT (initialised via create_model, pretrained=False,
exactly as SAN does). SED intermediate features are fused sequentially and additively into
the image token sequence at evenly-spaced depths — shallow features first (res2), deep
features last (clip_vis_dense) — then the tokens are projected to a spatial map matching
clip_vis_dense's dimensions.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.convnext import LayerNorm2d

from timm import create_model
from timm.models.vision_transformer import VisionTransformer


class FusionLayer(nn.Module):
    """Additive fusion layer that projects a spatial feature map into a token sequence.

    Mirrors AddFusion from SAN:
    https://github.com/MendelXu/SAN/blob/main/san/model/layers.py
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm = LayerNorm2d(in_channels)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        spatial_shape: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            x: image token sequence [B, L, C]
            y: SED feature map [B, in_channels, H, W]
            spatial_shape: (H_out, W_out) to bilinearly interpolate y to
        Returns:
            Fused token sequence [B, L, C]
        """
        B, L, C = x.shape
        y = F.interpolate(
            self.proj(self.norm(y)),
            size=spatial_shape,
            mode="bilinear",
            align_corners=False,
        )  # [B, C, H_out, W_out]
        return x + y.permute(0, 2, 3, 1).reshape(B, L, C)


class SideAdapter(nn.Module):
    """SAN-style side-adapter: patchifies the raw image and fuses SED features sequentially.

    Architecture (mirrors RegionwiseSideAdapterNetwork.forward_features):
        1. Patchify the raw image via the ViT's patch_embed.
        2. Add positional embeddings (bicubic-interpolated on-the-fly, as in SAN).
        3. Apply pre-norm.
        4. Before the first block (index 0): fuse res2   — shallowest SED feature.
        5. After block at ~depth/3:          fuse res3.
        6. After block at ~2*depth/3:        fuse res4.
        7. After the last block (index depth): fuse clip_vis_dense — deepest SED feature.
        Between blocks, positional embeddings are re-added (SAN forward_features pattern).
        8. Reshape tokens → spatial map, interpolate to clip_vis_dense dims, project.

    The ViT is initialised via ``timm.create_model(..., pretrained=False)`` and then
    modified exactly as SAN does: cls_token is removed, pos_embed is trimmed, and the
    final norm is replaced with nn.Identity().

    Args:
        image_size:     Square input image side length passed to timm.
        patch_size:     Patch side length for the ViT tokeniser.
        embed_dim:      Transformer embedding dimension.
        depth:          Number of transformer blocks.
        num_heads:      Number of self-attention heads.
        drop_path_rate: Stochastic depth rate.
        out_channels:   Output channels (= clip_vis_dense channels = 768).
        vit_variant:    timm ViT variant used for SAN-style initialisation.

    Inputs:
        image:        [B, 3, H_img, W_img]
        sed_features: dict with keys 'res2' [B,192,*], 'res3' [B,384,*],
                      'res4' [B,768,*], 'clip_vis_dense' [B,768,H_c,W_c]

    Output:
        Tensor [B, out_channels, H_c, W_c]
    """

    # SED intermediate feature channel counts (fixed by the SED model)
    _SED_CHANNELS: Dict[str, int] = {
        "res2": 192,
        "res3": 384,
        "res4": 768,
        "clip_vis_dense": 768,
    }
    # Fusion order: shallow → deep, mirroring SAN's CLIP feature list ordering
    _FUSE_ORDER: List[str] = ["res2", "res3", "res4", "clip_vis_dense"]

    def __init__(
        self,
        image_size: int = 768,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 5,
        num_heads: int = 6,
        drop_path_rate: float = 0.0,
        out_channels: int = 768,
        vit_variant: str = "vit_tiny_patch16_224",
    ) -> None:
        super().__init__()
        self._loaded = False
        self.embed_dim = embed_dim
        self.out_channels = out_channels
        self._patch_size = (patch_size, patch_size)
        self._grid_size = (image_size // patch_size, image_size // patch_size)

        # ------------------------------------------------------------------
        # ViT — SAN-style initialisation
        # san/model/side_adapter/side_adapter.py  RegionwiseSideAdapterNetwork.from_config()
        # ------------------------------------------------------------------
        vit: VisionTransformer = create_model(
            vit_variant,
            pretrained=True,
            img_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            drop_path_rate=drop_path_rate,
            fc_norm=False,
            num_classes=0,
        )
        # SAN __init__: remove cls_token and trim its position from pos_embed
        if vit.cls_token is not None:
            vit.pos_embed = nn.Parameter(vit.pos_embed[:, 1:, ...])
        del vit.cls_token
        vit.cls_token = None
        # SAN __init__: replace output norm with identity (we handle norm externally)
        del vit.norm
        vit.norm = nn.Identity()

        self.vit = vit

        # ------------------------------------------------------------------
        # Fusion layers — one per SED feature scale (SAN AddFusion-style)
        # ------------------------------------------------------------------
        self.fusion_layers = nn.ModuleDict({
            name: FusionLayer(ch, embed_dim)
            for name, ch in self._SED_CHANNELS.items()
        })

        # Fusion schedule — mirrors SAN's default ["0->0","3->1","6->2","9->3"]
        # for a 12-block transformer:
        #   0           → fuse res2          (before any block)
        #   depth//3    → fuse res3          (after ~1/3 of blocks)
        #   2*depth//3  → fuse res4          (after ~2/3 of blocks)
        #   depth-1     → fuse clip_vis_dense (after second-to-last block, so the
        #                                      final block actually processes it)
        raw_idxs: List[int] = [0, depth // 3, 2 * depth // 3, depth - 1]
        # Guarantee strictly increasing indices (handles small depth values)
        for k in range(1, len(raw_idxs)):
            if raw_idxs[k] <= raw_idxs[k - 1]:
                raw_idxs[k] = raw_idxs[k - 1] + 1
        self.fusion_map: Dict[int, str] = dict(zip(raw_idxs, self._FUSE_ORDER))

        # ------------------------------------------------------------------
        # Output projection: embed_dim → out_channels
        # ------------------------------------------------------------------
        self.out_proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    # ------------------------------------------------------------------
    def _get_pos_embed(self, h: int, w: int) -> torch.Tensor:
        """Return pos_embed bicubic-interpolated to grid (h, w) if needed."""
        pos = self.vit.pos_embed                  # [1, ori_h*ori_w, C]
        ori_h, ori_w = self._grid_size
        if h == ori_h and w == ori_w:
            return pos
        return (
            F.interpolate(
                pos.reshape(1, ori_h, ori_w, self.embed_dim).permute(0, 3, 1, 2),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )
            .flatten(2)
            .permute(0, 2, 1)
        )  # [1, h*w, C]

    # ------------------------------------------------------------------
    def _fuse(
        self,
        block_idx: int,
        x: torch.Tensor,
        sed_features: Dict[str, torch.Tensor],
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Apply the scheduled fusion for block_idx (no-op if not in schedule)."""
        if block_idx not in self.fusion_map:
            return x
        feat_name = self.fusion_map[block_idx]
        return self.fusion_layers[feat_name](x, sed_features[feat_name], (h, w))

    # ------------------------------------------------------------------
    def is_loaded(self):  
        return self._loaded
    
    def loaded(self, loaded):
        self._loaded = loaded
    def forward(
        self,
        image: torch.Tensor,
        sed_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            image:        Raw input image [B, 3, H_img, W_img].
            sed_features: Dict with 'res2', 'res3', 'res4', 'clip_vis_dense'.

        Returns:
            Tensor [B, out_channels, H_c, W_c] — same spatial dims as clip_vis_dense.
        """
        B = image.shape[0]
        H_c, W_c = sed_features["clip_vis_dense"].shape[-2:]
        ph, pw = self._patch_size

        # (1) Patchify image  (SAN: x, (h, w) = vit.patch_embed(image))
        x = self.vit.patch_embed(image)           # [B, L, embed_dim]
        h = image.shape[-2] // ph
        w = image.shape[-1] // pw

        # (2) Positional embedding + pre-norm  (SAN forward_features pattern)
        pos = self._get_pos_embed(h, w)           # [1, L, embed_dim]
        x = x + pos
        x = self.vit.norm_pre(x)

        # (3) Fuse before any block  (SAN: fuse(0, ...))
        x = self._fuse(0, x, sed_features, h, w)

        # (4) Transformer blocks with sequential SED fusion
        #     After each block, fuse the next SED feature scale if scheduled.
        #     Re-add positional embeddings between blocks (SAN pattern).
        num_blocks = len(self.vit.blocks)
        for i, blk in enumerate(self.vit.blocks, start=1):
            x = blk(x)
            x = self._fuse(i, x, sed_features, h, w)
            if i < num_blocks:
                x = x + pos                       # SAN: x = x + pos_embed

        # (5) Reshape tokens → spatial feature map
        x = x.permute(0, 2, 1).reshape(B, self.embed_dim, h, w)

        # (6) Interpolate to clip_vis_dense spatial dims (if patch grid differs)
        if (h, w) != (H_c, W_c):
            x = F.interpolate(x, size=(H_c, W_c), mode="bilinear", align_corners=False)

        # (7) Project to output channels and L2-normalise along channel dim
        return F.normalize(self.out_proj(x), dim=1)   # [B, out_channels, H_c, W_c]



class SideAdapterConv(nn.Module):
    def __init__(self, stochastic_depth_prob: float = 0.0, layer_scale: float = 1e-6):
        super(SideAdapterConv, self).__init__()
        
        self._loaded = False

        norm_layer = partial(LayerNorm2d, eps=1e-6)

        # Stem
        self._stem = Conv2dNormActivation(
            3,
            96,
            kernel_size=5,
            stride=2,
            padding=2,
            norm_layer=norm_layer,
            activation_layer=None,
            bias=True,
        )

        # Architecture — produces one output feature per SED scale:
        #   block0 (96→192) + downsample   → adapter at res2 spatial dims
        #   fuse res2 → fusion_block → out_res2           [B, 192, H/4,  W/4]
        #   transition (192→384 + pool)    → res3 spatial dims
        #   fuse res3 → fusion_block → out_res3           [B, 384, H/8,  W/8]
        #   transition (384→768 + pool)    → res4 spatial dims
        #   fuse res4 → fusion_block → out_res4           [B, 768, H/16, W/16]
        #   transition (pool)              → clip_vis_dense spatial dims
        #   fuse clip  → fusion_block → out_clip          [B, 768, H/32, W/32]
        _feature_names = ['res2', 'res3', 'res4', 'clip_vis_dense']
        _channels      = {'res2': 192, 'res3': 384, 'res4': 768, 'clip_vis_dense': 768}
        _sed_channels  = {'res2': 192, 'res3': 384, 'res4': 768, 'clip_vis_dense': 768}

        num_layers_per_block = 4
        total_blocks = num_layers_per_block * (1 + len(_feature_names))  # block0 + 4 fusion blocks
        stage_block_id = 0

        # Block 0: stem expansion 96 → 192 (before any SED fusion)
        block0_layers: list[nn.Module] = []
        for _ in range(num_layers_per_block):
            sd_prob = stochastic_depth_prob * stage_block_id / max(total_blocks - 1, 1)
            block0_layers.append(CNBlock(96, layer_scale, sd_prob, multiplier_linear=0.05))
            stage_block_id += 1
        block0_layers.append(norm_layer(96))
        block0_layers.append(nn.Conv2d(96, 192, kernel_size=1, stride=1))
        self._block0 = nn.Sequential(*block0_layers)
        self._downsample0 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fusion norms: LayerNorm2d on each SED feature before summation
        self._fusion_norms = nn.ModuleDict({
            f: LayerNorm2d(_sed_channels[f])
            for f in _feature_names
        })

        # Fusion blocks: process the fused feature at each scale (channels unchanged)
        self._fusion_blocks = nn.ModuleDict()
        for fname in _feature_names:
            ch = _channels[fname]
            stage: list[nn.Module] = []
            for _ in range(num_layers_per_block):
                sd_prob = stochastic_depth_prob * stage_block_id / max(total_blocks - 1, 1)
                stage.append(CNBlock(ch, layer_scale, sd_prob, multiplier_linear=0.05))
                stage_block_id += 1
            stage.append(norm_layer(ch))
            self._fusion_blocks[fname] = nn.Sequential(*stage)

        # Transition layers: channel change + spatial downsampling between scales
        self._transitions = nn.ModuleDict({
            'res2': nn.Sequential(
                nn.Conv2d(192, 384, kernel_size=1, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ),
            'res3': nn.Sequential(
                nn.Conv2d(384, 768, kernel_size=1, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ),
            'res4': nn.MaxPool2d(kernel_size=2, stride=2),
        })
    
    def is_loaded(self):  
        return self._loaded
    
    def loaded(self, loaded):
        self._loaded = loaded

    def _fuse(self, x: torch.Tensor, sed_feat: torch.Tensor, name: str) -> torch.Tensor:
        """Align, add, and L2-normalise a SED feature into the adapter feature map."""
        if sed_feat.shape[-2:] != x.shape[-2:]:
            sed_feat = F.interpolate(sed_feat, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return F.normalize(x + self._fusion_norms[name](sed_feat), dim=1)

    def forward(self, x: torch.Tensor, shallow_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Stem + block 0: image → [B, 192, H/4, W/4]
        x = self._stem(x)           # [B,  96, H/2, W/2]
        x = self._block0(x)         # [B, 192, H/2, W/2]
        x = self._downsample0(x)    # [B, 192, H/4, W/4]  ← res2 spatial size

        # res2: fuse → process → normalize → output
        x = self._fuse(x, shallow_features['res2'], 'res2')
        out_res2 = F.normalize(self._fusion_blocks['res2'](x), dim=1)  # [B, 192, H/4,  W/4]

        # transition res2 → res3 scale
        x = self._transitions['res2'](out_res2)             # [B, 384, H/8,  W/8]

        # res3: fuse → process → normalize → output
        x = self._fuse(x, shallow_features['res3'], 'res3')
        out_res3 = F.normalize(self._fusion_blocks['res3'](x), dim=1)  # [B, 384, H/8,  W/8]

        # transition res3 → res4 scale
        x = self._transitions['res3'](out_res3)             # [B, 768, H/16, W/16]

        # res4: fuse → process → normalize → output
        x = self._fuse(x, shallow_features['res4'], 'res4')
        out_res4 = F.normalize(self._fusion_blocks['res4'](x), dim=1)  # [B, 768, H/16, W/16]

        # transition res4 → clip_vis_dense scale
        x = self._transitions['res4'](out_res4)             # [B, 768, H/32, W/32]

        # clip_vis_dense: fuse → process → normalize → output
        x = self._fuse(x, shallow_features['clip_vis_dense'], 'clip_vis_dense')
        out_clip = F.normalize(self._fusion_blocks['clip_vis_dense'](x), dim=1)  # [B, 768, H/32, W/32]

        return {
            'res2':           out_res2,
            'res3':           out_res3,
            'res4':           out_res4,
            'clip_vis_dense': out_clip,
        }

class SideAdapterConvnext(nn.Module):
    def __init__(self, stochastic_depth_prob: float = 0.0, layer_scale: float = 1e-6):
        super(SideAdapterConvnext, self).__init__()
        
        self._loaded = False

        norm_layer = partial(LayerNorm2d, eps=1e-6)

        self._clip_upsamples = nn.ModuleDict({
            'res2': nn.Conv2d(192, 768, kernel_size=1, bias=False),
            'res3': nn.Conv2d(384, 768, kernel_size=1, bias=False),
            'res4': nn.Identity(),
            'clip_vis_dense': nn.Identity(),
        })

        self._clip_downsamples = nn.ModuleDict({
            'res2': nn.Conv2d(768, 192, kernel_size=1, bias=False),
            'res3': nn.Conv2d(768, 384, kernel_size=1, bias=False),
            'res4': nn.Identity(),
            'clip_vis_dense': nn.Identity(),
        })

        # Stem
        self._stem = Conv2dNormActivation(
            3,
            96,
            kernel_size=5,
            stride=2,
            padding=2,
            norm_layer=norm_layer,
            activation_layer=None,
            bias=True,
        )

        block_settings = [
            CNBlockConfig(96, 192, 4),
            CNBlockConfig(192*2, 192, 4),
            CNBlockConfig(384+192, 384, 4),
            CNBlockConfig(768+384, 768, 4),
            CNBlockConfig(768, 768, 4),
        ]

        self._blocks = nn.ModuleList()
        self._downsamples = nn.ModuleList()

        total_stage_blocks = sum(cnf.num_layers for cnf in block_settings)
        stage_block_id = 0
        for macro_block_id, cnf in enumerate(block_settings):
            # Bottlenecks
            stage: list[nn.Module] = []
            for _ in range(cnf.num_layers):
                # adjust stochastic depth probability based on the depth of the stage block
                sd_prob = stochastic_depth_prob * stage_block_id / (total_stage_blocks - 1.0)
                stage.append(CNBlockConvnext(cnf.input_channels, layer_scale, sd_prob, multiplier_linear=0.05))
                
                stage_block_id += 1

            stage.append(norm_layer(cnf.input_channels))
            stage.append(nn.Conv2d(cnf.input_channels, cnf.out_channels, kernel_size=1, stride=1))
            self._downsamples.append(nn.MaxPool2d(kernel_size=2, stride=2))

            self._blocks.append(nn.Sequential(*stage))
    
    def is_loaded(self):  
        return self._loaded
    
    def loaded(self, loaded):
        self._loaded = loaded
    
    def forward(self, x, shallow_features):
        x = self._stem(x)

        x = self._blocks[0](x)
        x = self._downsamples[0](x)

        feature_names = ['res2', 'res3', 'res4', 'clip_vis_dense']


        features = {}
        features_clip_size = {}
        for block, downsample, f_name in zip(self._blocks[1:], self._downsamples[1:], feature_names):
            if f_name == 'clip_vis_dense':
                x = F.normalize(x + shallow_features[f_name], dim=1)
            else:
                x = torch.cat([x, shallow_features[f_name]], dim=1)
            x = block(x)
            x_clip = F.normalize(self._clip_upsamples[f_name](x), dim=1)
            features_clip_size[f_name] = x_clip
            x = F.normalize(self._clip_downsamples[f_name](x_clip), dim=1)
            features[f_name] = x
            x = downsample(x)

        return features, features_clip_size


if __name__ == "__main__":
    # Actual SED feature dimensions for a 768x768 clip_image input:
    #   res2           [B, 192, 192, 192]  (stride 4  → 768/4)
    #   res3           [B, 384,  96,  96]  (stride 8  → 768/8)
    #   res4           [B, 768,  48,  48]  (stride 16 → 768/16)
    #   clip_vis_dense [B, 768,  24,  24]  (CLIP ViT fixed output grid)
    B = 2
    image = torch.randn(B, 3, 768, 768)
    features = {
        "res2":          torch.randn(B, 192, 192, 192),
        "res3":          torch.randn(B, 384,  96,  96),
        "res4":          torch.randn(B, 768,  48,  48),
        "clip_vis_dense": torch.randn(B, 768,  24,  24),
    }
    adapter = SideAdapterConvnext()
    outputs = adapter(image, features)
    print("model_size:", sum(p.numel() for p in adapter.parameters()))
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")
    # Expected:
    #   res2:           [B, 192, 192, 192]
    #   res3:           [B, 384,  96,  96]
    #   res4:           [B, 768,  48,  48]
    #   clip_vis_dense: [B, 768,  24,  24]


        
    