"""Frozen DINOv2-B/14 condition encoder, reusing ComfyUI's native Dinov2Model.

ComfyUI already ships comfy.image_encoders.dino2.Dinov2Model (used by CLIPVisionLoader,
DepthAnything3, MoGe, BiRefNet). VOVR uses a plain dinov2_vitb14 (patch 14, 12 layers,
dim 768, 12 heads, no register tokens) and takes the patch tokens after block 8
(without final LayerNorm). We reuse the native module + CoreModelPatcher so load/unload
and caching go through ComfyUI's model management.
"""
import os
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
from comfy.image_encoders.dino2 import Dinov2Model

DINO2_BASE_CONFIG = {
    "hidden_size": 768,
    "use_mask_token": True,
    "patch_size": 14,
    "image_size": 518,
    "num_channels": 3,
    "num_attention_heads": 12,
    "initializer_range": 0.02,
    "attention_probs_dropout_prob": 0.0,
    "hidden_dropout_prob": 0.0,
    "hidden_act": "gelu",
    "mlp_ratio": 4,
    "model_type": "dinov2",
    "num_hidden_layers": 12,
    "layer_norm_eps": 1e-6,
    "qkv_bias": True,
    "use_swiglu_ffn": False,
    "layerscale_value": 1.0,
    "drop_path_rate": 0.0,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
}

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def convert_hub_dinov2_sd(sd):
    """Map torch.hub facebookresearch/dinov2 dinov2_vitb14 keys -> ComfyUI Dinov2Model keys."""
    out = {}
    for k, v in sd.items():
        if k.startswith("head."):
            continue
        if k == "pos_embed":
            out["embeddings.position_embeddings"] = v
        elif k == "cls_token":
            out["embeddings.cls_token"] = v
        elif k == "mask_token":
            out["embeddings.mask_token"] = v
        elif k.startswith("patch_embed.proj."):
            out["embeddings.patch_embeddings.projection." + k.split(".", 2)[2]] = v
        elif k.startswith("norm."):
            out["layernorm." + k.split(".", 1)[1]] = v
        elif k.startswith("blocks."):
            parts = k.split(".")
            idx = parts[1]
            rest = ".".join(parts[2:])
            if rest.startswith("attn.qkv."):
                suffix = rest[len("attn.qkv."):]
                dim = v.shape[0] // 3
                q, kk, vv = v.chunk(3, dim=0)
                base = f"encoder.layer.{idx}.attention.attention."
                out[base + "query." + suffix] = q
                out[base + "key." + suffix] = kk
                out[base + "value." + suffix] = vv
            elif rest.startswith("attn.proj."):
                out[f"encoder.layer.{idx}.attention.output.dense." + rest[len("attn.proj."):]] = v
            elif rest == "ls1.gamma":
                out[f"encoder.layer.{idx}.layer_scale1.lambda1"] = v
            elif rest == "ls2.gamma":
                out[f"encoder.layer.{idx}.layer_scale2.lambda1"] = v
            elif rest.startswith("norm1."):
                out[f"encoder.layer.{idx}.norm1." + rest[len("norm1."):]] = v
            elif rest.startswith("norm2."):
                out[f"encoder.layer.{idx}.norm2." + rest[len("norm2."):]] = v
            elif rest.startswith("mlp.fc1."):
                out[f"encoder.layer.{idx}.mlp.fc1." + rest[len("mlp.fc1."):]] = v
            elif rest.startswith("mlp.fc2."):
                out[f"encoder.layer.{idx}.mlp.fc2." + rest[len("mlp.fc2."):]] = v
            else:
                raise ValueError(f"Unknown DINOv2 hub key: {k}")
        else:
            raise ValueError(f"Unknown DINOv2 hub key: {k}")
    return out


def build_dinov2_patcher(sd, fast_disk=False):
    """Build a frozen native Dinov2Model wrapped in CoreModelPatcher."""
    if "blocks.0.attn.qkv.weight" in sd or "patch_embed.proj.weight" in sd:
        sd = convert_hub_dinov2_sd(sd)
    load_device = comfy.model_management.text_encoder_device()
    offload_device = comfy.model_management.text_encoder_offload_device()
    dtype = comfy.model_management.text_encoder_dtype(load_device)
    model = Dinov2Model(DINO2_BASE_CONFIG, dtype, offload_device, comfy.ops.manual_cast)
    m, u = model.load_state_dict(sd, strict=False, assign=False)
    if len(m) > 0:
        raise RuntimeError(f"DINOv2-B/14 missing keys: {m[:10]}")
    model.eval().requires_grad_(False)
    patcher = comfy.model_patcher.CoreModelPatcher(
        model, load_device=load_device, offload_device=offload_device, fast_disk=fast_disk)
    return patcher


@torch.no_grad()
def dino_frame_features(frames, dino_patcher, layer=8, resolution=512):
    """frames: [B, 3, N, H, W] in [-1, 1] -> [B, N, L, 768] patch tokens of block `layer`."""
    comfy.model_management.load_models_gpu([dino_patcher])
    model = dino_patcher.model
    device = dino_patcher.load_device
    feats = []
    size = 224 * (resolution // 256)
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
    for i in range(frames.shape[2]):
        x = (frames[:, :, i].to(device) * 0.5 + 0.5)
        x = (x - mean) / std
        x = F.interpolate(x, size=size, mode='bicubic', antialias=False)
        # native get_intermediate_layers, apply_norm=False matches official blocks[:layer+1]
        tokens = model.get_intermediate_layers(x, [layer], apply_norm=False)[0][0]
        feats.append(tokens)
    return torch.stack(feats, dim=1)
