# ComfyUI-VOVR — Vision-Only Video Restoration (VOVR-Fast)
基于 [PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR) 的 ComfyUI 插件。Base on [PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR)

## Tips
* 模型基于512训练，为达成最佳效果，任意边缩放为512较佳 . models based on 512 training, for the best effect, any side scaling to 512 is best.  
* 快速解码用lrdec（官方默认），fc为完整 FC-VAE 解码（细节更细、更慢）. fast decoding use lrdec (official default), fc is the full FC-VAE decoding (more detailed and slower)  

## 1.Installation  
  In the ./ComfyUI/custom_nodes directory, run the following:   
```
git clone https://github.com/smthemex/ComfyUI-VOVR
```
## 2. Models

[VOVR-official](https://huggingface.co/VCLab-PolyU/VOVR)   # dit not support ComfyUI
[VOVR-comfy](https://huggingface.co/smthem/VOVR-comfy)
```
ComfyUI/models/
├── diffusion_models/vovr_dit_g02_2k_bf16.safetensors # merged lora and emb
├── vae
     ├──vovr_lrdec_4k_ema.safetensors
     ├──vovr_fcvae_ema.safetensors
     └──vovr_tae_bi_ema.safetensors
├── clip_vision/dinov2_vitb14_comfy.safetensors
```

## 3 .Example
![](https://github.com/smthemex/ComfyUI-VOVR/blob/main/example_workflows/example.png)

## 4. Citation

```
@misc{sun2026vovr,
      title={VOVR: Effective Vision-Only Video Restoration}, 
      author={Yujing Sun and Rongyuan Wu and Lingchen Sun and Shuaizheng Liu and Zhengqiang Zhang and Lei Zhang},
      year={2026},
      eprint={2612.37737},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.37737}, 
}
```
