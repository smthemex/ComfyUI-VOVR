"""ComfyUI nodes for VOVR (Vision-Only Video Restoration, one-step VSR).

Native reuse:
  * DiT: comfy.sd.load_diffusion_model_state_dict -> Wan2.1-T2V 1.3B ModelPatcher
    (825 keys 1:1 after LoRA folding; supports fp8/int8/partial load/vbar/caching)
  * DINOv2-B/14: comfy.image_encoders.dino2.Dinov2Model + CoreModelPatcher
  * VAE/TAE/LRDec: vendored pure-torch official modules on comfy.ops.manual_cast + CoreModelPatcher
"""
import json
import os
import sys

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.storage
import comfy.utils
import folder_paths

NODE_DIR = os.path.dirname(os.path.abspath(__file__))
if NODE_DIR not in sys.path:
    sys.path.insert(0, NODE_DIR)

from .vovr_core.dino import build_dinov2_patcher
from .vovr_core.fcvae import AutoencoderWan
from .vovr_core.tae_bi import TAEBi
from .vovr_core.tae_bi_lr import LRCondDecoder
from .vovr_core.vovr_runner import FCVaeCodec, LRDecCodec, TAEBiCodec, run_vovr


class MLPProj(torch.nn.Module):
    """ComfyUI ops version of VOVR's img_emb (DINO 768 -> DiT dim)."""

    def __init__(self, in_dim, out_dim, operations=None, device=None, dtype=None):
        super().__init__()
        ops = operations or comfy.ops.manual_cast
        self.proj = torch.nn.Sequential(
            ops.LayerNorm(in_dim, device=device, dtype=dtype),
            ops.Linear(in_dim, in_dim, device=device, dtype=dtype),
            torch.nn.GELU(),
            ops.Linear(in_dim, out_dim, device=device, dtype=dtype),
            ops.LayerNorm(out_dim, device=device, dtype=dtype),
        )

    def forward(self, x):
        return self.proj(x)


def _filter_files(folder, prefixes):
    try:
        return [f for f in folder_paths.get_filename_list(folder)
                if any(f.lower().startswith(p) for p in prefixes)]
    except Exception:
        return []


class VOVRDiTLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_name": (_filter_files("diffusion_models", ("vovr_",)),),
            "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_dit"
    CATEGORY = "VOVR"
    DESCRIPTION = "Loads the converted VOVR DiT (native Wan2.1-T2V-1.3B keys, LoRA folded). " \
                  "The DINOv2 img_emb projector is kept as a separate managed patcher."

    def load_dit(self, unet_name, weight_dtype):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        img_sd = {k[len("vovr_img_emb."):]: v for k, v in sd.items() if k.startswith("vovr_img_emb.")}
        if not img_sd:
            raise RuntimeError(f"{unet_name} has no vovr_img_emb keys; run tools/convert_vovr.py first")
        for k in list(sd):
            if k.startswith("vovr_img_emb."):
                sd.pop(k)
        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2
        patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, metadata=metadata)
        if patcher is None:
            raise RuntimeError("ComfyUI could not detect VOVR DiT as a Wan2.1 model")
        load_device = patcher.load_device
        offload_device = patcher.offload_device
        dim = 1536
        img_emb = MLPProj(768, dim, operations=comfy.ops.manual_cast,
                          device=offload_device, dtype=torch.bfloat16)
        m, u = img_emb.load_state_dict(img_sd, strict=True)
        img_emb.eval().requires_grad_(False)
        # Keep img_emb as a plain 3MB module attached to the patcher object (NOT add_object_patch,
        # NOT a CoreModelPatcher): with dynamic VRAM an object-patched submodule's weights get
        # scanned into WAN21's backup, while unpatch_model restores the object patch to None
        # before restore_loaded_backups -> 'NoneType' has no 'proj'. A plain attribute avoids
        # all patcher lifecycle conflicts and costs only ~3MB on device.
        patcher.vovr_img_emb = img_emb
        patcher.cached_patcher_init = (VOVRDiTLoader._reload, (path, model_options, metadata))
        return (patcher,)

    @staticmethod
    def _reload(path, model_options, metadata):
        sd, _ = comfy.utils.load_torch_file(path, return_metadata=False)
        img_sd = {k[len("vovr_img_emb."):]: v for k, v in sd.items() if k.startswith("vovr_img_emb.")}
        for k in list(sd):
            if k.startswith("vovr_img_emb."):
                sd.pop(k)
        patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, metadata=metadata)
        img_emb = MLPProj(768, 1536, operations=comfy.ops.manual_cast,
                          device=patcher.offload_device, dtype=torch.bfloat16)
        img_emb.load_state_dict(img_sd, strict=True)
        img_emb.eval().requires_grad_(False)
        patcher.vovr_img_emb = img_emb
        return patcher


class VOVRDinoLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "dino_name": (_filter_files("clip_vision", ("dinov2_vitb14",)),),
        }}

    RETURN_TYPES = ("VOVR_DINO",)
    FUNCTION = "load_dino"
    CATEGORY = "VOVR"
    DESCRIPTION = "Loads frozen DINOv2-B/14 into ComfyUI's native Dinov2Model + CoreModelPatcher."

    def load_dino(self, dino_name):
        path = folder_paths.get_full_path_or_raise("clip_vision", dino_name)
        sd = comfy.utils.load_torch_file(path)
        patcher = build_dinov2_patcher(sd, fast_disk=comfy.storage.state_dict_fast_disk(sd))
        return (patcher,)


class VOVRVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "encoder": (["tae", "fc"],),
            "decoder": (["lrdec", "tae", "fc"],),
        }}

    RETURN_TYPES = ("VOVR_VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "VOVR"
    DESCRIPTION = "Loads VOVR's LQ encoder and SR decoder. lrdec = LR-conditioned TAE-bi decoder (default, fast)."

    def load_vae(self, encoder, decoder):
        load_device = comfy.model_management.get_torch_device()
        offload_device = comfy.model_management.unet_offload_device()

        def _load(name, builder):
            path = folder_paths.get_full_path_or_raise("vae", name)
            sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
            arch = json.loads(metadata["arch"]) if metadata and "arch" in metadata else {}
            model = builder(arch)
            m, u = model.load_state_dict(sd, strict=True)
            model.eval().requires_grad_(False)
            return comfy.model_patcher.CoreModelPatcher(
                model, load_device=load_device, offload_device=offload_device,
                fast_disk=comfy.storage.state_dict_fast_disk(sd))

        enc_p = _load("vovr_tae_bi_ema.safetensors" if encoder == "tae" else "vovr_fcvae_ema.safetensors",
                      lambda a: TAEBi(**a) if encoder == "tae" else AutoencoderWan())
        if decoder == "lrdec":
            dec_p = _load("vovr_lrdec_4k_ema.safetensors", lambda a: LRCondDecoder(**a))
            dec_codec = LRDecCodec(dec_p)
        elif decoder == "tae":
            dec_p = _load("vovr_tae_bi_ema.safetensors", lambda a: TAEBi(**a))
            dec_codec = TAEBiCodec(dec_p)
        else:
            dec_p = _load("vovr_fcvae_ema.safetensors", lambda a: AutoencoderWan())
            dec_codec = FCVaeCodec(dec_p)
        enc_codec = TAEBiCodec(enc_p) if encoder == "tae" else FCVaeCodec(enc_p)
        return ({"enc_codec": enc_codec, "dec_codec": dec_codec,
                 "encoder": encoder, "decoder": decoder},)


class VOVRSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "dino": ("VOVR_DINO",),
            "vae": ("VOVR_VAE",),
            "images": ("IMAGE",),
        }, "optional": {
            "scale": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "tile_size": ("INT", {"default": 512, "min": 128, "max": 2048, "step": 16}),
            "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 1024, "step": 16}),
            "dino_tile_batch_size": ("INT", {"default": 4, "min": 1, "max": 16, "step": 1}),
            "vae_mode": (["stream", "full"],),
            "dit_dtype": (["bf16", "fp32"],),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "sample"
    CATEGORY = "VOVR"
    DESCRIPTION = "VOVR one-step vision-only video super-resolution. Input IMAGE is [T,H,W,3] in [0,1]; " \
                  "output is [T,H*scale,W*scale,3] float32 in [0,1]. tile_size is in SR pixels (default 512)."

    def sample(self, model, dino, vae, images, scale=4, seed=0, tile_size=512,
               tile_overlap=128, dino_tile_batch_size=4, vae_mode="stream", dit_dtype="bf16"):
        img_emb = getattr(model, "vovr_img_emb", None)
        return (run_vovr(
            model, dino, vae["enc_codec"], vae["dec_codec"], images,
            img_emb=img_emb,
            scale=scale, seed=seed, tile_size=tile_size, tile_overlap=tile_overlap,
            dino_tile_batch_size=dino_tile_batch_size, vae_mode=vae_mode,
            dit_dtype=torch.bfloat16 if dit_dtype == "bf16" else torch.float32),)


NODE_CLASS_MAPPINGS = {
    "VOVRDiTLoader": VOVRDiTLoader,
    "VOVRDinoLoader": VOVRDinoLoader,
    "VOVRVAELoader": VOVRVAELoader,
    "VOVRSampler": VOVRSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VOVRDiTLoader": "VOVR DiT Loader",
    "VOVRDinoLoader": "VOVR DINOv2-B Loader",
    "VOVRVAELoader": "VOVR VAE Loader",
    "VOVRSampler": "VOVR Super-Resolution Sampler",
}
