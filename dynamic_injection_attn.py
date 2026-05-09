"""
Dynamic attention injection for SDXL B-LoRA: spike cross-attention at a target token column.

SDXL ``encode_prompt`` concatenates the two text encoder hidden states along the **feature**
axis (``torch.concat(..., dim=-1)``), not the sequence axis. Each sequence position therefore
pairs one CLIP-L token slice with one OpenCLIP token slice; the UNet cross-attention **key**
sequence length equals the padded token length (typically 77).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Literal

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention, AttnProcessor2_0
from diffusers.utils import deprecate


def get_token_index(
    tokenizer,
    prompt: str,
    target_word: str,
    *,
    max_length: int | None = None,
) -> int:
    """
    Find the sequence index of ``target_word`` in a **max-length padded** encoding of ``prompt``,
    using the same padding/truncation settings as SDXL's ``encode_prompt``.

    **Subword splitting:** ``target_word`` is encoded with ``add_special_tokens=False`` and
    located as a contiguous subsequence in ``prompt``'s ``input_ids``. If the word is split into
    multiple subword IDs, this returns the **first** matching position only; the additive mask
    then affects that column alone (not later sub-tokens). For multi-token instance strings,
    consider passing a shorter ``target_word`` that matches a single column, or extend the
    processor to mask a span.

    Raises ``ValueError`` if the subsequence cannot be found (e.g. typo or truncation removed it).
    """
    max_length = max_length or getattr(tokenizer, "model_max_length", 77)
    full = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    haystack = full["input_ids"][0].tolist()
    needle = tokenizer.encode(target_word, add_special_tokens=False)
    if not needle:
        raise ValueError("target_word tokenizes to an empty sequence")
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i
    raise ValueError(
        f"Could not find token id subsequence for {target_word!r} inside padded encoding of prompt. "
        "Check spelling, truncation, or try the other SDXL tokenizer if boundaries differ."
    )


def warn_if_tokenizer_index_mismatch(
    tokenizer,
    tokenizer_2,
    prompt: str,
    target_word: str,
    *,
    max_length: int | None = None,
) -> tuple[int, int]:
    """Return (idx_tokenizer, idx_tokenizer_2) and warn if they differ."""
    i1 = get_token_index(tokenizer, prompt, target_word, max_length=max_length)
    i2 = get_token_index(tokenizer_2, prompt, target_word, max_length=max_length)
    if i1 != i2:
        import warnings

        warnings.warn(
            f"Token start index for {target_word!r} differs between SDXL tokenizers "
            f"({i1} vs {i2}). Hidden states are fused per sequence index; prefer the index "
            f"from the tokenizer that aligns with your concept, often tokenizer_2 for SDXL.",
            UserWarning,
            stacklevel=2,
        )
    return i1, i2


def _strip_unet_prefix(block_key: str) -> str:
    return block_key[len("unet.") :] if block_key.startswith("unet.") else block_key


def blora_cross_attention_processor_names(unet, block_key: str) -> list[str]:
    """
    Names of **cross-attention** processors under a B-LoRA block (``attn2`` in
    ``BasicTransformerBlock``). Keys follow ``diffusers`` UNet ``attn_processors`` (no ``unet.`` prefix).
    """
    sub = _strip_unet_prefix(block_key)
    out: list[str] = []
    for name in unet.attn_processors:
        if sub not in name:
            continue
        if ".attn2" not in name:
            continue
        out.append(name)
    return sorted(out)


class DynamicInjectionAttnProcessor(AttnProcessor2_0):
    """
    Like ``AttnProcessor2_0``, but for **cross-attention** (``encoder_hidden_states`` set) adds an
    additive SDPA mask of shape ``(batch, heads, query_len, key_len)``.

    When ``cfg_split`` is True and batch size is even, the **first** half of the batch is treated
    as classifier-free **unconditional** (negative prompt) and gets no injection; the **second**
    half is **conditional** and receives 0 at ``target_token_idx`` and ``mask_value`` elsewhere on
    the text axis. This matches ``diffusers`` SDXL ordering
    ``torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)``.

    If ``cfg_split`` is False, every batch row gets the conditional mask (use when guidance is off
    and each row is a full conditional forward).
    """

    def __init__(
        self,
        target_token_idx: int,
        *,
        cfg_split: bool = True,
        mask_value: float = -10000.0,
    ):
        super().__init__()
        self.target_token_idx = int(target_token_idx)
        self.cfg_split = bool(cfg_split)
        self.mask_value = float(mask_value)

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if len(args) > 0 or kwargs.get("scale", None) is not None:
            deprecation_message = (
                "The `scale` argument is deprecated and will be ignored. Please remove it, as passing it will raise "
                "an error in the future. `scale` should directly be passed while calling the underlying pipeline "
                "component i.e., via `cross_attention_kwargs`."
            )
            deprecate("scale", "1.0.0", deprecation_message)

        # Self-attention / no text conditioning: behave exactly like the base processor.
        if encoder_hidden_states is None:
            return super().__call__(
                attn,
                hidden_states,
                encoder_hidden_states=None,
                attention_mask=attention_mask,
                temb=temb,
                *args,
                **kwargs,
            )

        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = encoder_hidden_states.shape

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        _, _, q_len, _ = query.shape
        _, _, kv_len, _ = key.shape
        if not (0 <= self.target_token_idx < kv_len):
            raise IndexError(
                f"target_token_idx={self.target_token_idx} out of range for key length {kv_len} "
                "(truncation or wrong tokenizer index)."
            )

        inj = torch.full(
            (kv_len,),
            self.mask_value,
            device=query.device,
            dtype=query.dtype,
        )
        inj[self.target_token_idx] = 0.0
        inj = inj.view(1, 1, 1, kv_len).expand(batch_size, attn.heads, q_len, kv_len)

        if self.cfg_split and batch_size >= 2 and batch_size % 2 == 0:
            half = batch_size // 2
            cond = torch.zeros_like(inj)
            cond[half:] = inj[half:]
            inj = cond
        elif self.cfg_split and batch_size >= 2 and batch_size % 2 != 0:
            import warnings

            warnings.warn(
                f"DynamicInjectionAttnProcessor cfg_split=True but batch_size={batch_size} is odd; "
                "applying injection to all rows (no CFG split).",
                UserWarning,
                stacklevel=2,
            )

        if attention_mask is not None:
            attention_mask = attention_mask + inj
        else:
            attention_mask = inj

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states


def apply_dynamic_injection_processors(
    unet,
    *,
    content_target_idx: int | None = None,
    style_target_idx: int | None = None,
    content_block_key: str | None = None,
    style_block_key: str | None = None,
    cfg_split: bool | None = None,
    mask_value: float = -10000.0,
) -> dict[str, Any]:
    """
    After ``load_lora_into_unet``, replace **cross-attention** processors for B-LoRA content/style
    blocks with :class:`DynamicInjectionAttnProcessor`.

    Pass only the indices you need: e.g. style-only consistent-style runs set ``content_target_idx=None``.

    Returns the previous ``attn_processors`` mapping for restoration via ``unet.set_attn_processor``.

    ``cfg_split``: when ``None``, defaults to ``True`` (typical SDXL with classifier-free guidance).
    Set ``False`` when ``guidance_scale < 1`` or each batch row is a standalone conditional pass.
    """
    from blora_utils import BLOCKS

    if content_target_idx is None and style_target_idx is None:
        raise ValueError("At least one of content_target_idx or style_target_idx must be set.")

    content_block_key = content_block_key or BLOCKS["content"][0]
    style_block_key = style_block_key or BLOCKS["style"][0]

    content_names = (
        set(blora_cross_attention_processor_names(unet, content_block_key))
        if content_target_idx is not None
        else set()
    )
    style_names = (
        set(blora_cross_attention_processor_names(unet, style_block_key))
        if style_target_idx is not None
        else set()
    )
    overlap = content_names & style_names
    if overlap:
        raise ValueError(f"Content and style processor key sets overlap: {overlap}")

    if cfg_split is None:
        cfg_split = True

    prev = dict(unet.attn_processors)
    new_processors: dict[str, Any] = {}
    for name, proc in prev.items():
        if content_target_idx is not None and name in content_names:
            new_processors[name] = DynamicInjectionAttnProcessor(
                content_target_idx, cfg_split=cfg_split, mask_value=mask_value
            )
        elif style_target_idx is not None and name in style_names:
            new_processors[name] = DynamicInjectionAttnProcessor(
                style_target_idx, cfg_split=cfg_split, mask_value=mask_value
            )
        else:
            new_processors[name] = proc

    unet.set_attn_processor(new_processors)
    return prev


@contextmanager
def style_dynamic_injection(
    pipeline,
    prompt: str,
    style_target: str = "[v50]",
    *,
    tokenizer: Literal["tokenizer", "tokenizer_2", "warn_both"] = "tokenizer_2",
    max_length: int | None = None,
    cfg_split: bool | None = True,
    mask_value: float = -10000.0,
) -> Iterator[None]:
    """
    Style-only B-LoRA: temporarily install :func:`apply_dynamic_injection_processors` for the style
    block, using the token index of ``style_target`` inside this ``prompt`` (recompute per prompt).
    """
    if tokenizer == "warn_both":
        warn_if_tokenizer_index_mismatch(
            pipeline.tokenizer,
            pipeline.tokenizer_2,
            prompt,
            style_target,
            max_length=max_length,
        )
        tok = pipeline.tokenizer_2
    else:
        tok = pipeline.tokenizer_2 if tokenizer == "tokenizer_2" else pipeline.tokenizer
    idx = get_token_index(tok, prompt, style_target, max_length=max_length)
    prev = apply_dynamic_injection_processors(
        pipeline.unet,
        content_target_idx=None,
        style_target_idx=idx,
        cfg_split=cfg_split,
        mask_value=mask_value,
    )
    try:
        yield
    finally:
        pipeline.unet.set_attn_processor(prev)


def resolve_injection_indices_for_prompt(
    pipeline,
    prompt: str,
    content_target: str,
    style_target: str,
    *,
    tokenizer: Literal["tokenizer", "tokenizer_2", "warn_both"] = "tokenizer_2",
    max_length: int | None = None,
) -> tuple[int, int]:
    """
    Map content/style prompt substrings to UNet cross-attention column indices.

    **Pooled embeddings:** SDXL also uses ``pooled_prompt_embeds`` in ``added_cond_kwargs``; this
    function only addresses **sequence** columns in **encoder_hidden_states** passed to the UNet,
    not the pooled vector.

    Default ``tokenizer_2`` (OpenCLIP) matches common SDXL practice; use ``tokenizer`` for CLIP-ViT-L
    boundaries or ``warn_both`` to assert and warn on mismatch.
    """
    if tokenizer == "warn_both":
        warn_if_tokenizer_index_mismatch(
            pipeline.tokenizer,
            pipeline.tokenizer_2,
            prompt,
            content_target,
            max_length=max_length,
        )
        warn_if_tokenizer_index_mismatch(
            pipeline.tokenizer,
            pipeline.tokenizer_2,
            prompt,
            style_target,
            max_length=max_length,
        )
        tok = pipeline.tokenizer_2
    else:
        tok = pipeline.tokenizer_2 if tokenizer == "tokenizer_2" else pipeline.tokenizer
    return (
        get_token_index(tok, prompt, content_target, max_length=max_length),
        get_token_index(tok, prompt, style_target, max_length=max_length),
    )
