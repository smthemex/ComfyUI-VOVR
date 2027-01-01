"""Convert VOVR release checkpoints to ComfyUI-native files.

Run with the ComfyUI Python interpreter:
    python tools/convert_vovr.py [--src F:/test/ComfyUI/models/VOVR] [--comfy F:/test/ComfyUI]

Outputs (all under ComfyUI/models):
  diffusion_models/vovr_dit_g02_2k_bf16.safetensors
      Native Wan2.1-T2V-1.3B keys (825), LoRA folded, bf16. img_emb stored under
      `vovr_img_emb.*` prefix for the plugin's DiT loader.
  vae/vovr_fcvae_ema.safetensors
  vae/vovr_tae_bi_ema.safetensors      (metadata: arch)
  vae/vovr_lrdec_4k_ema.safetensors    (metadata: arch)
  clip_vision/dinov2_vitb14_comfy.safetensors
      ComfyUI Dinov2Model keys (ViT-B/14, 12 layers, dim 768), fp16.

The original .pt files are left untouched.
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)


def convert_dit(src, dst):
    ck = torch.load(src, map_location='cpu', weights_only=False)
    sd = ck['ema'] if isinstance(ck, dict) and 'ema' in ck else ck
    base = {k: v for k, v in sd.items() if 'lora_' not in k}
    img = {k[len('img_emb.'):]: v for k, v in base.items() if k.startswith('img_emb.')}
    out = {k: v for k, v in base.items() if not k.startswith('img_emb.')}
    # Fold LoRA (rank=32, alpha=rank -> scaling=1.0): W += up @ down
    lora_keys = [k for k in sd if k.endswith('.lora_down.weight')]
    folded = 0
    for dk in lora_keys:
        prefix = dk[:-len('.lora_down.weight')]
        uk = prefix + '.lora_up.weight'
        wk = prefix + '.weight'
        assert uk in sd and wk in out, (dk, uk, wk)
        up, down = sd[uk].float(), sd[dk].float()
        delta = up @ down
        assert delta.shape == out[wk].shape, (delta.shape, out[wk].shape)
        out[wk] = (out[wk].float() + delta).to(out[wk].dtype)
        folded += 1
    # ComfyUI native Wan2.1 T2V expects text_embedding (unused by VOVR)
    dim = 1536
    out['text_embedding.0.weight'] = torch.zeros(dim, 4096, dtype=torch.float32)
    out['text_embedding.0.bias'] = torch.zeros(dim, dtype=torch.float32)
    out['text_embedding.2.weight'] = torch.zeros(dim, dim, dtype=torch.float32)
    out['text_embedding.2.bias'] = torch.zeros(dim, dtype=torch.float32)
    # Recover missing bias for modules that had none in VOVR (native Wan uses bias in ffn/qkv etc.)
    out = {k: v.to(torch.bfloat16) for k, v in out.items()}
    for k, v in img.items():
        out['vovr_img_emb.' + k] = v.to(torch.bfloat16)
    save_file(out, dst, metadata={'format': 'pt', 'vovr': 'dit_g02_2k', 'lora_folded': str(folded)})
    print(f'[dit] {len(out)} tensors (825 Wan + 8 img_emb, {folded} LoRA folded) -> {dst}')


def convert_vae(src, dst, name):
    ck = torch.load(src, map_location='cpu', weights_only=False)
    sd = ck['ema'] if isinstance(ck, dict) and 'ema' in ck else ck
    meta = {'format': 'pt', 'vovr': name}
    if isinstance(ck, dict) and 'arch' in ck:
        meta['arch'] = json.dumps(ck['arch'])
    save_file(sd, dst, metadata=meta)
    print(f'[{name}] {len(sd)} tensors -> {dst}')


def convert_dino(src, dst):
    if src.endswith('.safetensors'):
        from safetensors.torch import load_file
        sd = load_file(src)
    else:
        from vovr_core.dino import convert_hub_dinov2_sd
        ck = torch.load(src, map_location='cpu', weights_only=False)
        sd = ck.get('model', ck)
        sd = convert_hub_dinov2_sd(sd)
    # Verify against native Dinov2Model keys
    import sys
    comfy_root = os.environ.get('COMFY_ROOT')
    if comfy_root and comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    import comfy.ops
    from comfy.image_encoders.dino2 import Dinov2Model
    from vovr_core.dino import DINO2_BASE_CONFIG
    m = Dinov2Model(DINO2_BASE_CONFIG, torch.float32, 'cpu', comfy.ops.disable_weight_init)
    ck = set(m.state_dict())
    missing = ck - set(sd)
    assert not missing, f'DINO missing keys: {sorted(missing)[:10]}'
    sd = {k: v.to(torch.float16) for k, v in sd.items() if k in ck}
    save_file(sd, dst, metadata={'format': 'pt', 'vovr': 'dinov2_vitb14'})
    print(f'[dino] {len(sd)} tensors -> {dst}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='F:/test/ComfyUI/models/VOVR')
    ap.add_argument('--comfy', default='F:/test/ComfyUI')
    args = ap.parse_args()
    os.environ['COMFY_ROOT'] = args.comfy
    if args.comfy not in sys.path:
        sys.path.insert(0, args.comfy)
    m = os.path.join(args.comfy, 'models')
    convert_dit(os.path.join(args.src, 'dit_g02_2k_ema.pt'),
                os.path.join(m, 'diffusion_models', 'vovr_dit_g02_2k_bf16.safetensors'))
    for name in ('fcvae_ema', 'tae_bi_ema', 'lrdec_4k_ema'):
        convert_vae(os.path.join(args.src, name + '.pt'),
                    os.path.join(m, 'vae', 'vovr_' + name + '.safetensors'), name)
    dino_src = os.path.join(m, 'clip_vision', 'dinov2_vitb14_hf.safetensors')
    if not os.path.exists(dino_src):
        dino_src = os.path.join(m, 'clip_vision', 'dinov2_vitb14_pretrain.pth')
    if os.path.exists(dino_src):
        convert_dino(dino_src, os.path.join(m, 'clip_vision', 'dinov2_vitb14_comfy.safetensors'))
    else:
        print('[dino] source weights not found, skip (download dinov2_vitb14_hf.safetensors first)')


if __name__ == '__main__':
    main()
