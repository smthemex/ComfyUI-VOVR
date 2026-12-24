# ComfyUI-VOVR — Vision-Only Video Restoration (VOVR-Fast)

基于 [PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR) 的 ComfyUI 插件，零修改 ComfyUI 源码。

## 架构与原生复用

| 层 | 实现 | ComfyUI 原生复用 |
|---|---|---|
| DiT | 30 层 Wan2.1-T2V-1.3B 骨架（dim=1536/30 层/12 头/ffn=8960，patch=(1,2,2)），加 DINOv2 交叉注意力 + 窗口因果分块 KV cache | **825 权重键 1:1**：`comfy.sd.load_diffusion_model_state_dict` → 原生 `WanModel` / ModelPatcher（fp8/int8、流式加载、卸载、缓存、注意力后端全白送）；只自写 forward 控制流（LoxiEdit 模式），所有带参层仍是原生 `comfy.ops` 模块 |
| DINOv2-B/14 | 冻结的视觉条件编码器（取 block 8 patch tokens，无 register tokens） | **原生 `comfy.image_encoders.dino2.Dinov2Model` + `CoreModelPatcher`** |
| LQ 编码器 / SR 解码器 | FutureCacheVAE（Wan2.1 形但双向时序卷积）、TAE-bi、LR 条件 TAE-bi 解码器 | 纯 torch 官方代码，卷积换成 `comfy.ops.manual_cast` + `CoreModelPatcher` 管理加载/卸载 |

> 关键：LoRA（rank=32, alpha=rank ⇒ scaling=1.0）已**折叠进基础权重**，无需 PEFT/diffusers 依赖；`img_emb`（768→1536）以 `vovr_img_emb.*` 前缀同文件存储，由 `VOVRDiTLoader` 以独立普通模块挂在 `MODEL` 对象上，由 `VOVRSampler` 显式传入（不走 object_patch，见下方显存策略）。

## 安装与权重准备

```bash
python tools/convert_vovr.py --src F:/test/ComfyUI/models/VOVR --comfy F:/test/ComfyUI
```

生成文件：
- `models/diffusion_models/vovr_dit_g02_2k_bf16.safetensors`（825 Wan 键 + 8 vovr_img_emb 键，300 组 LoRA 已折叠）
- `models/vae/vovr_fcvae_ema.safetensors` / `vovr_tae_bi_ema.safetensors` / `vovr_lrdec_4k_ema.safetensors`
- `models/clip_vision/dinov2_vitb14_comfy.safetensors`（需先下载 `dinov2_vitb14_hf.safetensors` 或 `dinov2_vitb14_pretrain.pth` 到 `models/clip_vision/`）

## 节点

| 节点 | 输入 | 输出 |
|---|---|---|
| `VOVR DiT Loader` | `unet_name`, `weight_dtype` | `MODEL` |
| `VOVR DINOv2-B Loader` | `dino_name` | `VOVR_DINO` |
| `VOVR VAE Loader` | `encoder` (tae/fc), `decoder` (lrdec/tae/fc) | `VOVR_VAE` |
| `VOVR Super-Resolution Sampler` | `model`, `dino`, `vae`, `images`, 可选 `scale`(4)/`seed`/`tile_size`(512)/`tile_overlap`(128)/`dino_tile_batch_size`(4)/`vae_mode`(stream)/`dit_dtype`(bf16) | `IMAGE` |

接线：`VOVRDiTLoader → VOVRSampler.model`；`VOVRDinoLoader → VOVRSampler.dino`；`VOVRVAELoader → VOVRSampler.vae`；`LoadImage/LoadVideo → VOVRSampler.images`；`VOVRSampler → SaveImage/SaveVideo`。

- 输入 `IMAGE` 为 `[T,H,W,3]` float32 `[0,1]`，输出 `[T,H*scale,W*scale,3]` `[0,1]`。
- `tile_size` 为 **SR 像素**（默认 512 = 训练分辨率，DiT 不外推更大 token 网格）；`tile_overlap` 默认 `tile_size//4`。
- `decoder=lrdec` 为官方默认的 LR 条件 TAE-bi 快速解码；`fc` 为完整 FC-VAE 解码（细节更细、更慢）。
- 帧数会被补齐到 4n+1（末尾重复最后一帧），输出裁回原帧数 T；空间按 16 反射填充后裁回。

## 依赖

仅 `torch`（ComfyUI 自带），无需 `timm` / `diffusers` / `peft` / `av` 运行时依赖。

## 显存策略（12GB 卡）

- LQ 画布（SR 尺寸的放大图）全程在 **CPU** 构造，编码时逐帧搬 GPU；不整体驻留 GPU。
- TAE-bi 编码：>2048² 时自动按 1024 tile + 384 overlap 分块且在 latent 空间余弦融合（overlap > 其 ~285px 感受野）；`TPool` 在超大帧改用逐帧累加，避免 2 帧 128ch 的 4GB 级 cat 临时张量。
- DiT 按 512 空间 tile 计算 + 窗口因果 KV cache；DINO 条件按 tile 微批，条件留 CPU。
- `img_emb` 是独立 3MB 普通模块（不走 object_patch / CoreModelPatcher：dynamic VRAM 下 object_patch 子模块会被扫进 WAN21 备份，`unpatch_model` 先把 object patch 恢复成 None → `'NoneType' object has no attribute 'proj'`，触发 OOM 后 `unload_all_models` 崩溃）。

实测（RTX 4070 12GB，LRDec，bf16，单帧）：
| 输入 LQ → SR | 峰值显存 | 耗时 |
|---|---|---|
| 512 → 2048 | ~8.0 GB（21 帧视频） | 42 s |
| 1024 → 4096 | ~5.1 GB | 35 s |
| 2048 → 8192 | ~5.6 GB | 143 s |

## 启动（白名单调试）

```
python -u main.py --temp-directory F:/test/workbuddy/_comfy_scratch_vovr --disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-VOVR --disable-auto-launch --port 8199
```
