"""VOVR-Fast one-step video super-resolution runner on ComfyUI native model management.

All heavy modules are ComfyUI model patchers (DiT via UNETLoader path, DINO via
CoreModelPatcher, VAE/TAE/LRDec via CoreModelPatcher). We call
comfy.model_management.load_models_gpu before each stage so quantization, partial
load, streaming and caching are handled by ComfyUI.
"""
import math
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

from .dit_forward import (build_window_causal_chunk_ranges, chunk_attention_ranges,
                          latent_group_first_frame, vovr_dit_forward)
from .dino import dino_frame_features
from .fcvae import AutoencoderWan
from .tae_bi import TAEBi, load_tae_bi
from .tae_bi_lr import LRCondDecoder, load_lr_decoder

ALIGN = 16
LATENTS_MEAN = [1.3068, -0.0326, -0.2221, 0.1064, -0.0892, 0.02, 0.0685, -0.0698,
                0.0314, -0.1548, 0.0853, -0.0282, 0.0981, -1.0086, -0.0086, -0.0877]
LATENTS_STD = [4.9462, 1.2425, 2.0584, 1.3359, 1.5224, 1.0824, 1.294, 1.178,
               1.5164, 1.8825, 1.4508, 1.0559, 1.2388, 3.7429, 1.2615, 3.0022]
CHUNK_ATTN_SIZES = (2, 2, 2)
DINO_LAYER = 8
DINO_RESOLUTION = 512
GAN_T = 1.0
GAN_NOISE_SCALE = 1.0
# TAE-bi LQ encoding tiles: above this SR area, encoding the full frame peaks ~9GB allocated
# (12GB card borderline); spatially tiled encoding with an overlap > TAE-bi's ~285px
# receptive field keeps activations bounded for any resolution.
ENC_TILED_THRESHOLD = 2048 * 2048
ENC_TILE = 1024
ENC_OVERLAP = 384


class LatentNorm:
    def __init__(self, mean, std, device):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)

    def norm(self, z):
        return (z - self.mean) / self.std

    def denorm(self, z):
        return z * self.std + self.mean


# --------------------------------------------------------------------------- codecs
class _CodecBase:
    """Inputs may be CPU tensors (canvas/clip live on CPU to keep 12GB VRAM safe);
    every op moves only the active frame/tile to the compute device."""

    def __init__(self, patcher):
        self.patcher = patcher
        self.device = comfy.model_management.get_torch_device()
        self.mem_required = 0

    def _m(self):
        comfy.model_management.load_models_gpu([self.patcher], memory_required=self.mem_required)
        return self.patcher.model


class TAEBiCodec(_CodecBase):
    """TAE-bi behind the FC VAE interface; latents stay in raw FC units."""

    def encode(self, video):
        return self._m().encode(video.to(self.device))

    def decode(self, latent):
        return self._m().decode(latent.to(self.device))

    def encode_stream(self, frames):
        from .tae_bi import StreamingTAEBi
        m = self._m()
        s = StreamingTAEBi(m)
        for frame in frames:
            for z in s.encode(frame[:, :, 0].to(self.device)):
                yield z[:, :, None]
        for z in s.flush_encoder():
            yield z[:, :, None]

    def decode_stream(self, latents):
        from .tae_bi import StreamingTAEBi
        m = self._m()
        s = StreamingTAEBi(m)
        for latent in latents:
            for frame in s.decode(latent[:, :, 0].to(self.device)):
                yield frame[:, :, None]
        for frame in s.flush_decoder():
            yield frame[:, :, None]


class FCVaeCodec(_CodecBase):
    def encode(self, video):
        return self._m().encode(video.to(self.device))

    def decode(self, latent):
        return self._m().decode(latent.to(self.device))

    def encode_stream(self, frames):
        m = self._m()
        state = None
        for frame in frames:
            if state is None:
                state = m.encoder.stream()
            for z in state.push(frame.to(self.device)):
                yield z
        for z in state.flush():
            yield z

    def decode_stream(self, latents):
        m = self._m()
        state = None
        for latent in latents:
            if state is None:
                state = m.decoder.stream()
            for frame in state.push(latent.to(self.device)):
                yield frame.clamp(-1, 1)
        for frame in state.flush():
            yield frame.clamp(-1, 1)


class LRDecCodec(_CodecBase):
    """LR-conditioned TAE-bi decoder (decode only, needs the LQ canvas at SR size)."""

    def decode(self, latent, lq):
        return self._m()(latent.to(self.device), lq.to(self.device))

    def decode_stream(self, latents, lq):
        from .tae_bi_lr import StreamingLRDecoder
        m = self._m()
        dev = self.device
        s = StreamingLRDecoder(m, lambda i: lq[:, :, min(i, lq.shape[2] - 1)].to(dev))
        for latent in latents:
            for frame in s.decode(latent[:, :, 0].to(dev)):
                yield frame[:, :, None]
        for frame in s.flush():
            yield frame[:, :, None]


def codec_encode(codec, video, mode):
    if mode == 'full':
        return codec.encode(video)
    return torch.cat([z for z in codec.encode_stream(
        (video[:, :, t:t + 1] for t in range(video.shape[2])))], dim=2)


def codec_encode_frames(codec, frames_iter):
    """Encode from a CPU frame generator [1,3,1,Hp,Wp]; never materializes the full canvas."""
    return torch.cat([z for z in codec.encode_stream(frames_iter)], dim=2)


def codec_decode(codec, latent, mode, lq=None):
    extra = () if lq is None else (lq,)
    if mode == 'full':
        return codec.decode(latent, *extra)
    frames = [f.detach().cpu() for f in codec.decode_stream(
        (latent[:, :, t:t + 1] for t in range(latent.shape[2])), *extra)]
    return torch.cat(frames, dim=2)


# --------------------------------------------------------------------------- tiling
def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def cosine_ramp(n, rising):
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, math.pi, n + 2)[1:-1])
    return ramp if rising else ramp.flip(0)


def tile_weight(starts, i, size):
    w = torch.ones(size)
    if i > 0:
        n = starts[i - 1] + size - starts[i]
        w[:n] = torch.minimum(w[:n], cosine_ramp(n, True))
    if i + 1 < len(starts):
        n = starts[i] + size - starts[i + 1]
        w[-n:] = torch.minimum(w[-n:], cosine_ramp(n, False))
    return w


# --------------------------------------------------------------------------- runner
@torch.no_grad()
def run_vovr(dit_patcher, dino_patcher, enc_codec, dec_codec, images,
             img_emb=None, scale=4, seed=0, tile_size=512, tile_overlap=128,
             dino_tile_batch_size=4, vae_mode='stream', dit_dtype=torch.bfloat16,
             progress_callback=None):
    """images: [T, H, W, 3] float32 in [0,1] -> [T, H*scale, W*scale, 3] float32 in [0,1].

    VRAM discipline for 12GB cards: the padded SR-size LQ canvas is built on CPU and
    streamed frame-by-frame to the GPU for encoding; only latents, one DiT spatial tile,
    and one decode tile ever live on GPU.
    """
    device = comfy.model_management.get_torch_device()
    # Match official uint8 quantization: /127.5 - 1. Keep lq on CPU (small).
    lq = (images.float() * 255).round().clamp(0, 255).to(torch.uint8)
    T, h, w = lq.shape[:3]
    H, W = h * scale, w * scale
    Hp, Wp = math.ceil(H / ALIGN) * ALIGN, math.ceil(W / ALIGN) * ALIGN
    assert Hp - H < H and Wp - W < W, f"{W}x{H} is too small to reflect-pad to {Wp}x{Hp}"
    T_pad = 1 + math.ceil((T - 1) / 4) * 4
    num_latents = 1 + (T_pad - 1) // 4

    def canvas_frame(t):
        """Padded SR-size LQ frame t on CPU: [1, 3, Hp, Wp] in [-1, 1]."""
        x = lq[min(t, T - 1)].permute(2, 0, 1)[None].float() / 127.5 - 1
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        return F.pad(x, (0, Wp - W, 0, Hp - H), mode='reflect')

    def canvas_tile(t, y0, x0, th_, tw_, local_ok=True):
        """Tile [y0:y0+th_, x0:x0+tw_] of the padded SR canvas on CPU.

        When the tile origin is a multiple of `scale`, local bilinear resize is bit-identical
        to resizing the full frame then cropping (tile coordinates are 16-aligned).
        """
        if not local_ok:
            return canvas_frame(t)[..., y0:y0 + th_, x0:x0 + tw_]
        sub_h = min(y0 + th_, H) - y0
        sub_w = min(x0 + tw_, W) - x0
        lq_f = lq[min(t, T - 1)].permute(2, 0, 1)[None].float() / 127.5 - 1
        crop = lq_f[:, :, y0 // scale:(y0 + sub_h) // scale, x0 // scale:(x0 + sub_w) // scale]
        x = F.interpolate(crop, size=(sub_h, sub_w), mode='bilinear', align_corners=False)
        if sub_h < th_ or sub_w < tw_:
            x = F.pad(x, (0, tw_ - sub_w, 0, th_ - sub_h), mode='reflect')
        return x

    torch.manual_seed(seed)
    noise = torch.randn(1, 16, num_latents, Hp // 8, Wp // 8, device=device)
    th, tw = min(tile_size, Hp), min(tile_size, Wp)
    ys, xs = tile_starts(Hp, th, tile_overlap), tile_starts(Wp, tw, tile_overlap)
    latent_ys, latent_xs = [v // 8 for v in ys], [v // 8 for v in xs]
    lth, ltw = th // 8, tw // 8
    local_ok = scale in (1, 2, 4, 8) and all(v % scale == 0 for v in (*ys, *xs))

    # -- LQ encode: stream CPU canvas to GPU, never materialize the full clip on GPU.
    # Above ENC_TILED_THRESHOLD pixels the frame is encoded in overlapping spatial tiles so
    # the TAE-bi shallow activations (~64ch at SR resolution) stay bounded.
    lnorm = LatentNorm(LATENTS_MEAN, LATENTS_STD, device)
    enc_th, enc_tw = min(ENC_TILE, Hp), min(ENC_TILE, Wp)
    tiled = vae_mode == 'stream' and Hp * Wp > ENC_TILED_THRESHOLD
    if tiled:
        enc_ys = tile_starts(Hp, enc_th, ENC_OVERLAP)
        enc_xs = tile_starts(Wp, enc_tw, ENC_OVERLAP)
        local_ok = local_ok and scale in (1, 2, 4, 8) and \
            all(v % scale == 0 for v in (*enc_ys, *enc_xs))
        if not local_ok:
            tiled = False
    enc_tile_area = (enc_th * enc_tw) if tiled else (Hp * Wp)
    enc_codec.mem_required = int(enc_tile_area * 64 * 2 * 3)
    comfy.model_management.load_models_gpu([enc_codec.patcher], memory_required=enc_codec.mem_required)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        if tiled:
            elth, eltw = enc_th // 8, enc_tw // 8
            enc_lat_ys, enc_lat_xs = [v // 8 for v in enc_ys], [v // 8 for v in enc_xs]
            z_acc = torch.zeros(1, 16, num_latents, Hp // 8, Wp // 8, device=device)
            w_acc = torch.zeros(Hp // 8, Wp // 8, device=device)
            for yi, y0 in enumerate(enc_ys):
                for xi, x0 in enumerate(enc_xs):
                    frames = (canvas_tile(t, y0, x0, enc_th, enc_tw, local_ok)[:, :, None]
                              for t in range(T_pad))
                    zt = codec_encode_frames(enc_codec, frames)
                    wgt = (tile_weight(enc_lat_ys, yi, elth)[:, None]
                           * tile_weight(enc_lat_xs, xi, eltw)[None]).to(device)
                    ly0, lx0 = y0 // 8, x0 // 8
                    z_acc[:, :, :, ly0:ly0 + elth, lx0:lx0 + eltw] += zt * wgt
                    w_acc[ly0:ly0 + elth, lx0:lx0 + eltw] += wgt
                    del zt
            z_lq = lnorm.norm(z_acc / w_acc[None, None, None]).float()
            del z_acc, w_acc
        elif vae_mode == 'stream':
            frames = (canvas_frame(t)[:, :, None] for t in range(T_pad))
            z_lq = lnorm.norm(codec_encode_frames(enc_codec, frames)).float()
        else:
            clip = torch.stack([canvas_frame(t)[:, :, None] for t in range(T_pad)], dim=2)
            z_lq = lnorm.norm(codec_encode(enc_codec, clip, 'full')).float()
            del clip
    assert z_lq.shape[2:] == (num_latents, Hp // 8, Wp // 8), z_lq.shape

    # -- DINO conditions + DiT (one tile at a time, KV-cache chunk by chunk)
    if img_emb is not None:
        img_emb = img_emb.to(device)
    comfy.model_management.load_models_gpu([dit_patcher])
    dm = dit_patcher.model.diffusion_model
    frame_indices = [latent_group_first_frame(k) for k in range(num_latents)]
    z_sum = torch.zeros_like(z_lq, device='cpu')
    weight_sum = torch.zeros(Hp // 8, Wp // 8)
    tiles = [(yi, xi, y0, x0) for yi, y0 in enumerate(ys) for xi, x0 in enumerate(xs)]
    tile_count = len(tiles)
    pbar = comfy.utils.ProgressBar(tile_count)
    total_chunks = len(build_window_causal_chunk_ranges(num_latents, CHUNK_ATTN_SIZES[1], CHUNK_ATTN_SIZES[0]))

    for batch_start in range(0, tile_count, dino_tile_batch_size):
        tile_batch = tiles[batch_start:batch_start + dino_tile_batch_size]
        comfy.model_management.load_models_gpu([dino_patcher, dit_patcher])
        cond_batch = dino_tile_batch_conds(
            lambda t, y0, x0, height, width: canvas_tile(t, y0, x0, height, width, local_ok),
            frame_indices, num_latents,
            [(y0, x0, th, tw) for _, _, y0, x0 in tile_batch],
            dino_patcher).cpu()
        for batch_index, (yi, xi, y0, x0) in enumerate(tile_batch):
            ly0, lx0 = y0 // 8, x0 // 8
            weight = (tile_weight(latent_ys, yi, lth)[:, None]
                      * tile_weight(latent_xs, xi, ltw)[None]).to(device)
            conds = cond_batch[batch_index:batch_index + 1].to(device)
            tile_lq = z_lq[..., ly0:ly0 + lth, lx0:lx0 + ltw]
            tile_noise = noise[..., ly0:ly0 + lth, lx0:lx0 + ltw]
            z_tile = gan_latent_tile(dm, tile_lq, tile_noise, conds, dit_dtype, img_emb=img_emb)
            z_sum[..., ly0:ly0 + lth, lx0:lx0 + ltw] += (z_tile * weight).cpu()
            weight_sum[ly0:ly0 + lth, lx0:lx0 + ltw] += weight.cpu()
            pbar.update(1)
            if progress_callback is not None:
                progress_callback(batch_start + batch_index + 1, tile_count, total_chunks)
        del cond_batch
    z_sr = (z_sum / weight_sum[None, None, None]).to(device)
    del tile_lq, tile_noise, conds, z_tile, weight
    del z_lq, noise, z_sum, weight_sum
    torch.cuda.empty_cache()

    # -- SR decode
    comfy.model_management.load_models_gpu([dec_codec.patcher])
    z_denorm = lnorm.denorm(z_sr)
    need_lq = isinstance(dec_codec, LRDecCodec)
    sr_sum = None
    sr_w = torch.zeros(Hp, Wp)
    for yi, y0 in enumerate(ys):
        for xi, x0 in enumerate(xs):
            ly0, lx0 = y0 // 8, x0 // 8
            z_tile = z_denorm[:, :, :, ly0:ly0 + lth, lx0:lx0 + ltw].contiguous()
            lq_tile = None
            if need_lq:
                # Build only this tile's LQ canvas on CPU (never the full-resolution clip)
                lq_tile = torch.stack(
                    [canvas_tile(t, y0, x0, th, tw, local_ok)[0] for t in range(T_pad)],
                    dim=1).to(torch.float16)[None].to(device).float()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                decoded = codec_decode(dec_codec, z_tile, vae_mode, lq_tile)
            decoded = decoded.float().cpu() if decoded.is_cuda else decoded.float()
            assert decoded.shape[-2:] == (th, tw), decoded.shape
            if sr_sum is None:
                sr_sum = torch.zeros(1, 3, decoded.shape[2], Hp, Wp)
            pixel_weight = tile_weight(ys, yi, th)[:, None] * tile_weight(xs, xi, tw)[None, :]
            sr_sum[:, :, :, y0:y0 + th, x0:x0 + tw] += decoded * pixel_weight
            sr_w[y0:y0 + th, x0:x0 + tw] += pixel_weight
            del z_tile, decoded, lq_tile
    sr = sr_sum / sr_w
    out = sr[0, :, :T, :H, :W] * 0.5 + 0.5
    return out.clamp(0, 1).permute(1, 2, 3, 0).contiguous().float()


def dino_tile_batch_conds(tile_frame_fn, frame_indices, num_latents, tiles, dino_patcher):
    """Build chunk-aligned DINOv2 conditions for a micro-batch of equally sized spatial tiles.

    tile_frame_fn(t, y0, x0, height, width) -> [1, 3, height, width] CPU tile of LQ frame t.
    """
    features = []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        for t in frame_indices:
            batch = torch.cat([
                tile_frame_fn(t, y0, x0, height, width).contiguous()
                for y0, x0, height, width in tiles
            ])
            features.append(
                dino_frame_features(batch[:, :, None], dino_patcher, DINO_LAYER, DINO_RESOLUTION)[:, 0])
            del batch
        features = torch.stack(features, dim=1)
        conditions = [features[:, lo:end].mean(dim=1)
                      for _, end, lo in chunk_attention_ranges(num_latents, CHUNK_ATTN_SIZES)]
        return torch.stack(conditions, dim=1)


def gan_latent_tile(dm, z_lq, noise, conds, dit_dtype=torch.bfloat16, img_emb=None):
    """Run one spatial latent tile chunk-by-chunk with the self-attention KV cache."""
    first, chunk, _ = CHUNK_ATTN_SIZES
    z_t = noise * GAN_NOISE_SCALE
    t_vec = torch.full((1,), GAN_T, device=noise.device)
    kv_cache = [dict() for _ in dm.blocks]
    outputs = []
    for k, (start, end) in enumerate(build_window_causal_chunk_ranges(noise.shape[2], chunk, first)):
        inp = torch.cat([z_lq[:, :, start:end], z_t[:, :, start:end]], dim=1)
        u = vovr_dit_forward(dm, inp, t_vec, conds[:, k:k + 1], kv_cache=kv_cache,
                             frame_offset=start, write_kv_cache=True,
                             chunk_attn_sizes=CHUNK_ATTN_SIZES, dit_dtype=dit_dtype,
                             img_emb=img_emb)
        outputs.append(z_t[:, :, start:end] - GAN_T * u)
    return torch.cat(outputs, dim=2)
