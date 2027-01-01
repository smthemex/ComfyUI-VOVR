"""VOVR DiT forward control flow, built on ComfyUI's native WanModel submodules.

The released VOVR DiT is a Wan2.1-T2V-1.3B-shaped backbone (dim=1536, 30 layers,
12 heads, ffn=8960, patch=(1,2,2)) with two differences:
  * cross-attention context is DINOv2-B/14 patch tokens projected by img_emb (768->dim)
    instead of T5 text embeddings;
  * self-attention uses window-causal chunk attention with a streaming KV cache.

Weight keys (after folding LoRA and dropping img_emb/text_embedding) are 1:1 with
comfy.ldm.wan.model.WanModel(..., model_type='t2v'), so every parameter-bearing layer
here is a native comfy.ops module: quantization, partial load, vbar streaming,
attention backend and load/unload all come from ComfyUI for free.

Only control flow is rewritten here (LoxiEdit pattern), no new nn.Module layers.
"""
import torch
import torch.nn.functional as F

from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.wan.model import sinusoidal_embedding_1d


# --------------------------------------------------------------------------- chunk geometry
def build_window_causal_chunk_ranges(latent_frames, chunk_size, first_chunk_size=1):
    assert chunk_size > 0 and first_chunk_size > 0 and latent_frames > 0
    first_end = min(first_chunk_size, latent_frames)
    ranges = [(0, first_end)]
    start = first_end
    while start < latent_frames:
        end = min(start + chunk_size, latent_frames)
        ranges.append((start, end))
        start = end
    return ranges


def window_causal_history_frames(chunk_size, window_size):
    return max(0, (int(window_size) - 1) * int(chunk_size))


def parse_chunk_attn_sizes(sizes):
    if sizes is None:
        return None
    sizes = tuple(int(s) for s in sizes)
    assert len(sizes) == 3 and min(sizes) > 0, sizes
    return sizes


def chunk_attention_ranges(latent_frames, sizes):
    first, chunk, window = parse_chunk_attn_sizes(sizes)
    history = window_causal_history_frames(chunk, window)
    return [(start, end, max(0, start - history))
            for start, end in build_window_causal_chunk_ranges(latent_frames, chunk, first)]


def latent_group_first_frame(latent_index):
    """FC VAE latent 0 starts at pixel frame 0; latent k>0 starts at 4k-3."""
    return 0 if latent_index == 0 else 4 * latent_index - 3


# --------------------------------------------------------------------------- self-attention
def _native_attn(q, k, v, heads, transformer_options, dtype):
    """Call ComfyUI's native attention backend with uniform half dtype (official attention() semantics)."""
    q = q.to(dtype).flatten(2)
    k = k.to(dtype).flatten(2)
    v = v.to(dtype).flatten(2)
    return optimized_attention(
        AttentionTensorContainer(q),
        AttentionTensorContainer(k),
        AttentionTensorContainer(v),
        heads=heads, transformer_options=transformer_options)


def _vovr_self_attn(attn, x, grid_size, freqs, chunk_attn=None, kv_cache=None,
                    transformer_options=None, attn_dtype=torch.bfloat16):
    """Native q/k/v/o/norm_q/norm_k + window-causal KV cache + native optimized_attention.

    x: [B, S, C]; freqs: [1, S, head_dim/2] rotation matrix from dm.rope_encode.
    """
    b, s, n, d = *x.shape[:2], attn.num_heads, attn.head_dim
    q = attn.norm_q(attn.q(x)).view(b, s, n, d)
    k = attn.norm_k(attn.k(x)).view(b, s, n, d)
    v = attn.v(x).view(b, s, n, d)
    topts = transformer_options or {}

    if chunk_attn is None:
        q = apply_rope_native(q, freqs)
        k = apply_rope_native(k, freqs)
        out = _native_attn(q, k, v, n, topts, attn_dtype)
        return attn.o(out)

    frame_offset = chunk_attn['frame_offset']
    ft = chunk_attn['frame_tokens']
    # freqs is built for frames [frame_offset, frame_offset+f)
    q = apply_rope_native(q, freqs).to(attn_dtype)
    k = apply_rope_native(k, freqs).to(attn_dtype)
    v = v.to(attn_dtype)
    k_all, v_all = k, v
    if kv_cache is not None and 'k' in kv_cache:
        k_all = torch.cat([kv_cache['k'], k], dim=1)
        v_all = torch.cat([kv_cache['v'], v], dim=1)
    kv_start = frame_offset - (k_all.size(1) - s) // ft

    outs = []
    for start, end, lo in chunk_attn['ranges']:
        assert lo >= kv_start, (
            f"chunk [{start},{end}) needs history from frame {lo}, "
            f"but the KV cache only reaches back to frame {kv_start}")
        qc = q[:, (start - frame_offset) * ft:(end - frame_offset) * ft]
        kc = k_all[:, (lo - kv_start) * ft:(end - kv_start) * ft]
        vc = v_all[:, (lo - kv_start) * ft:(end - kv_start) * ft]
        outs.append(_native_attn(qc, kc, vc, n, topts, attn_dtype))
    out = torch.cat(outs, dim=1)

    if kv_cache is not None and chunk_attn['write_kv_cache']:
        keep = chunk_attn['history_tokens']
        if keep > 0:
            kv_cache['k'] = k_all[:, -keep:].detach()
            kv_cache['v'] = v_all[:, -keep:].detach()
        else:
            kv_cache.pop('k', None)
            kv_cache.pop('v', None)
    return attn.o(out)


_ROPE_CACHE = {}


def freqs_for_chunk(grid_size, frame_offset, device, dtype, head_dim=128):
    """Rebuild the comfy rotation matrix for frames [frame_offset, frame_offset+f)."""
    return _gram_rope(grid_size[0], grid_size[1], grid_size[2], frame_offset, device, dtype, head_dim)


def _gram_rope(f, h, w, t_start, device, dtype, head_dim=128):
    """Equivalent to WanModel.rope_encode(f, h, w, t_start=t_start)."""
    key = (f, h, w, t_start, head_dim, str(device), dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    d = head_dim
    axes_dim = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]
    from comfy.ldm.flux.layers import EmbedND
    emb = EmbedND(dim=d, theta=10000.0, axes_dim=axes_dim)
    ids = torch.zeros((f, h, w, 3), device=device, dtype=torch.float32)
    ids[..., 0] = torch.linspace(t_start, t_start + f - 1, steps=f, device=device).reshape(-1, 1, 1)
    ids[..., 1] = torch.arange(h, device=device, dtype=torch.float32).reshape(1, -1, 1)
    ids[..., 2] = torch.arange(w, device=device, dtype=torch.float32).reshape(1, 1, -1)
    freqs = emb(ids.reshape(1, -1, 3)).movedim(1, 2)
    if len(_ROPE_CACHE) > 64:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = freqs
    return freqs


def apply_rope_native(x, freqs):
    from comfy.ldm.flux.math import apply_rope1
    return apply_rope1(x, freqs)


def _build_chunk_attn(grid_size, frame_offset, write_kv_cache, chunk_attn_sizes):
    if chunk_attn_sizes is None:
        return None
    f, h, w = grid_size
    total = int(frame_offset) + f
    assert total <= 1024, f"temporal RoPE table has 1024 positions, need {total}"
    _, chunk, window = chunk_attn_sizes
    history = window_causal_history_frames(chunk, window)
    ranges = []
    for start, end, lo in chunk_attention_ranges(total, chunk_attn_sizes):
        if end <= frame_offset:
            continue
        assert start >= frame_offset, (
            f"frame_offset={frame_offset} falls inside chunk [{start},{end})")
        ranges.append((start, end, lo))
    return dict(
        ranges=ranges,
        frame_offset=int(frame_offset),
        frame_tokens=h * w,
        history_tokens=history * h * w,
        write_kv_cache=bool(write_kv_cache),
    )


# --------------------------------------------------------------------------- block / model
def _vovr_block(block, x, e, grid_size, freqs, context, chunk_attn=None,
                kv_cache=None, transformer_options=None, attn_dtype=torch.bfloat16):
    """Official WanAttentionBlock math with VOVR chunk self-attention.

    x: [B, L, C]; e: [B, L, 6, C] fp32; context: [B, N, C] (already img_emb-projected).
    """
    dim = x.shape[-1]
    mod = comfy_cast_to(block.modulation, dtype=torch.float32, device=x.device)
    e = (mod.unsqueeze(0) + e).chunk(6, dim=2)

    normed = block.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2)
    y = _vovr_self_attn(block.self_attn, normed.type_as(x), grid_size, freqs,
                        chunk_attn=chunk_attn, kv_cache=kv_cache,
                        transformer_options=transformer_options, attn_dtype=attn_dtype)
    x = x + y.float() * e[2].squeeze(2)

    if chunk_attn is None:
        assert context.dim() == 3, context.shape
        x = x + _vovr_cross_attn(block, x, context, transformer_options, attn_dtype)
    else:
        assert context.dim() == 4 and context.shape[1] == len(chunk_attn['ranges']), \
            (context.shape, chunk_attn['ranges'])
        ft = chunk_attn['frame_tokens']
        offset = chunk_attn['frame_offset']
        norm_x = block.norm3(x)
        cross = []
        for i, (start, end, _) in enumerate(chunk_attn['ranges']):
            lo, hi = (start - offset) * ft, (end - offset) * ft
            cross.append(_vovr_cross_attn(block, norm_x[:, lo:hi], context[:, i], transformer_options, attn_dtype))
        x = x + torch.cat(cross, dim=1)

    y = block.ffn(block.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
    x = x + y.float() * e[5].squeeze(2)
    return x


def _vovr_cross_attn(block, x, context, transformer_options=None, attn_dtype=torch.bfloat16):
    """Official WanCrossAttention: q from x, k/v from context, no RoPE."""
    attn = block.cross_attn
    b, n, d = x.size(0), attn.num_heads, attn.head_dim
    q = attn.norm_q(attn.q(x)).view(b, -1, n, d)
    k = attn.norm_k(attn.k(context)).view(b, -1, n, d)
    v = attn.v(context).view(b, -1, n, d)
    out = _native_attn(q, k, v, n, transformer_options or {}, attn_dtype)
    return attn.o(out)


def comfy_cast_to(tensor, dtype, device):
    import comfy.model_management
    return comfy.model_management.cast_to(tensor, dtype=dtype, device=device)


@torch.no_grad()
def vovr_dit_forward(dm, x, t, clip_fea, kv_cache=None, frame_offset=0,
                     write_kv_cache=False, chunk_attn_sizes=(2, 2, 2),
                     dit_dtype=torch.bfloat16, transformer_options=None, img_emb=None):
    """One VOVR DiT forward (or one chunk of a streaming GAN forward).

    dm: native comfy.ldm.wan.model.WanModel (t2v, img_emb=None).
    img_emb: separate MLPProj(768->dim) module managed by its own patcher / .to(device).
    x:        [B, 32, F, H, W] = cat([z_lq, z_t], dim=1)
    t:        [B] flow time (gan_t=1.0 for released model)
    clip_fea: [B, K, N, 768] for chunked, [B, N, 768] for full attention
    Returns velocity [B, 16, F, H, W] fp32.
    """
    device = x.device
    chunk_attn_sizes = parse_chunk_attn_sizes(chunk_attn_sizes)
    with torch.autocast('cuda', dtype=dit_dtype, enabled=(device.type == 'cuda' and dit_dtype in (torch.float16, torch.bfloat16))):
        x = dm.patch_embedding(x.float()).to(x.dtype)
        grid_size = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        b, seq_len = x.shape[:2]

        with torch.amp.autocast('cuda', dtype=torch.float32, enabled=device.type == 'cuda'):
            e = dm.time_embedding(
                sinusoidal_embedding_1d(dm.freq_dim, t.unsqueeze(1).expand(b, seq_len).flatten())
                .unflatten(0, (b, seq_len)).float())
            e0 = dm.time_projection(e).unflatten(2, (6, dm.dim))

        chunk_attn = _build_chunk_attn(grid_size, frame_offset, write_kv_cache, chunk_attn_sizes)
        if chunk_attn is None:
            assert clip_fea.dim() == 3, clip_fea.shape
        else:
            assert clip_fea.dim() == 4 and clip_fea.shape[1] == len(chunk_attn['ranges']), \
                (clip_fea.shape, chunk_attn['ranges'])
        freq = _gram_rope(grid_size[0], grid_size[1], grid_size[2], frame_offset, device, x.dtype,
                          dm.dim // dm.num_heads)
        proj = img_emb if img_emb is not None else dm.img_emb
        context = proj(clip_fea)
        if kv_cache is not None:
            assert chunk_attn is not None, "kv_cache streaming requires chunk_attn_sizes"
            assert len(kv_cache) == len(dm.blocks)

        attn_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        for i, block in enumerate(dm.blocks):
            x = _vovr_block(block, x, e0, grid_size, freq, context,
                            chunk_attn=chunk_attn,
                            kv_cache=kv_cache[i] if kv_cache is not None else None,
                            transformer_options=transformer_options, attn_dtype=attn_dtype)

        # Head (official fp32 modulation)
        with torch.amp.autocast('cuda', dtype=torch.float32, enabled=device.type == 'cuda'):
            e_head = (comfy_cast_to(dm.head.modulation, dtype=torch.float32, device=device)
                      + e.unsqueeze(2)).chunk(2, dim=2)
            out = dm.head.head(dm.head.norm(x) * (1 + e_head[1].squeeze(2)) + e_head[0].squeeze(2))
        return dm.unpatchify(out, grid_size).float()
