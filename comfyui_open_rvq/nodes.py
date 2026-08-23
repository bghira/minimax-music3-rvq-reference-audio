# Copyright 2026 SimpleTuner contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

from pathlib import Path

import comfy.model_management
import comfy.model_prefetch
import comfy.utils
import folder_paths
import torch
from comfy.ldm.minimax_music.ar import (
    AUDIO_FRAMES_PER_SECOND,
    CFG_SCALE,
    CFG_TOP_K,
    MAX_AUDIO_FRAMES,
    MAX_PROMPT_TOKENS,
    MiniMaxMusic3AR,
    sample_topk,
)
from comfy.ldm.minimax_music.prompt import AUDIO_CODE_OFFSET
from comfy.text_encoders.minimax_music import MiniMaxMusic3TEModel

from ..minimax_music3_reference_adapter import MiniMaxMusic3ReferenceAdapter, continuation_frame_count

REPO_ROOT = Path(__file__).resolve().parents[1]

ENCODER_FOLDER = "minimax_music3_rvq_encoders"
REFERENCE_CANDIDATE_COUNT = 5
DEFAULT_REFERENCE_INTERVAL = 5
DEFAULT_CONTINUATION_SECONDS = 30.0
REFERENCE_MODE = "reference"
CONTINUATION_MODE = "continuation"
folder_paths.add_model_folder_path(
    ENCODER_FOLDER,
    str(Path(folder_paths.models_dir) / ENCODER_FOLDER),
    is_default=True,
)
bundled_encoders = REPO_ROOT / "encoders"
if bundled_encoders.is_dir():
    folder_paths.add_model_folder_path(ENCODER_FOLDER, str(bundled_encoders))


def _run_depth(model: MiniMaxMusic3AR, device, execution_dtype, core):
    decoder = model.model.audio_decoder
    queue = comfy.model_prefetch.make_prefetch_queue(
        [[decoder, model.model.audio_extra_embedding]],
        device,
        {"prefetch_dynamic_vbars": True},
    )
    comfy.model_prefetch.prefetch_queue_pop(
        queue,
        device,
        decoder,
        execution_dtype,
        core=core,
        enable_graph=False,
    )
    comfy.model_prefetch.prefetch_queue_pop(queue, device, None)


def _sample_semantic_candidates(model, hidden, semantic_candidates, cfg_scale, top_k, generator):
    if model.model.pruned_lm_head:
        logits = model.model.lm_head_pruned(hidden).float()
        token_candidates = semantic_candidates + 1
        offset = 1
    else:
        logits = model.model.lm_head(hidden).float()
        token_candidates = semantic_candidates + AUDIO_CODE_OFFSET
        offset = AUDIO_CODE_OFFSET
    token_candidates = token_candidates.to(device=logits.device, dtype=torch.long).unsqueeze(0)
    conditioned = logits[:1].gather(-1, token_candidates)
    unconditioned = logits[1:2].gather(-1, token_candidates)
    guided = unconditioned + (conditioned - unconditioned) * cfg_scale
    selected_index = sample_topk(guided, min(top_k, guided.shape[-1]), generator).view(1, 1)
    return token_candidates.gather(-1, selected_index).squeeze(-1) - offset


@torch.inference_mode()
def replay_reference_codes(
    model,
    input_ids,
    semantic_candidates,
    seed,
    device,
    cfg_scale,
    top_k,
    reference_interval,
):
    if semantic_candidates.ndim != 2 or semantic_candidates.shape[0] == 0:
        raise ValueError("semantic candidates must have shape [frames, candidates]")
    if semantic_candidates.shape[1] != REFERENCE_CANDIDATE_COUNT:
        raise ValueError(f"semantic candidates must contain exactly {REFERENCE_CANDIDATE_COUNT} codes per frame")
    if not 1 <= reference_interval <= 10:
        raise ValueError("reference_interval must be between 1 and 10")

    frame_count = semantic_candidates.shape[0]
    prompt_tokens = int(input_ids.shape[1])
    if prompt_tokens > MAX_PROMPT_TOKENS:
        raise ValueError(f"MiniMax Music3 prompt has {prompt_tokens} tokens; maximum is {MAX_PROMPT_TOKENS}")
    input_ids = input_ids.to(device)
    semantic_candidates = semantic_candidates.to(device=device, dtype=torch.long)
    execution_dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
    unconditioned = input_ids.clone()
    from comfy.ldm.minimax_music.prompt import SPECIAL_TOKEN_IDS

    unconditioned[:, 1:-2] = SPECIAL_TOKEN_IDS["<|audio_cfg|>"]
    text_ids = torch.cat((input_ids, unconditioned), dim=0)

    def embed_text(token_ids):
        if model.model.pruned_embedding:
            return model.model.embed_tokens_prefill(token_ids, out_dtype=execution_dtype)
        return model.model.embed_tokens(token_ids, out_dtype=execution_dtype)

    past = model.model.init_kv_cache(2, prompt_tokens + frame_count + 2, device, execution_dtype)
    output = model.model(None, embeds=embed_text(text_ids), past_key_values=past, dtype=execution_dtype)
    last_hidden, past = output[0][:, -1], output[2]
    from comfy.ldm.minimax_music.ar import derive_seed

    generator = torch.Generator(device=device).manual_seed(derive_seed(seed, "ar"))
    vocab_mask = None
    if not model.model.pruned_lm_head:
        vocab_mask = torch.ones(model.model.vocab_size, dtype=torch.bool, device=device)
        vocab_mask[AUDIO_CODE_OFFSET : AUDIO_CODE_OFFSET + 16384] = False
        vocab_mask[SPECIAL_TOKEN_IDS["<|audio_end|>"]] = False

    warmup_c0, warmup_or_stop, stop_token = model._sample_c0(last_hidden, cfg_scale, top_k, generator, vocab_mask)
    if int(warmup_or_stop.item()) == stop_token:
        raise ValueError("the selected seed ended during the required AR warm-up frame")
    warmup_c0 = warmup_c0.repeat(2)
    warmup_embed = model._embed_c0(warmup_c0, execution_dtype)
    warmup: dict[str, torch.Tensor] = {}

    def warmup_core():
        warmup["codes"], _ = model._depth_codes(
            last_hidden,
            warmup_c0,
            warmup_embed,
            generator,
            execution_dtype,
            cfg_scale,
            top_k,
        )

    _run_depth(model, device, execution_dtype, warmup_core)
    feedback = model._embed_audio_frame(warmup["codes"], execution_dtype)
    output = model.model(None, embeds=feedback, past_key_values=past, dtype=execution_dtype)
    last_hidden, past = output[0][:, -1], output[2]

    all_semantic_candidates = torch.arange(16384, device=device, dtype=torch.long)
    frames = []
    for frame_index in range(frame_count):
        comfy.model_management.throw_exception_if_processing_interrupted()
        frame_candidates = (
            semantic_candidates[frame_index] if frame_index % reference_interval == 0 else all_semantic_candidates
        )
        c0 = _sample_semantic_candidates(
            model,
            last_hidden,
            frame_candidates,
            cfg_scale,
            top_k,
            generator,
        ).repeat(2)
        c0_embed = model._embed_c0(c0, execution_dtype)
        result: dict[str, torch.Tensor] = {}

        def depth_core(result=result, last_hidden=last_hidden, c0=c0, c0_embed=c0_embed):
            result["codes"], result["hidden"] = model._depth_codes(
                last_hidden,
                c0,
                c0_embed,
                generator,
                execution_dtype,
                cfg_scale,
                top_k,
            )

        _run_depth(model, device, execution_dtype, depth_core)
        frames.append(torch.cat((last_hidden[:1], result["hidden"]), dim=-1)[0].cpu())
        if frame_index + 1 < frame_count:
            feedback = model._embed_audio_frame(result["codes"], execution_dtype)
            output = model.model(None, embeds=feedback, past_key_values=past, dtype=execution_dtype)
            last_hidden, past = output[0][:, -1], output[2]
    return torch.stack(frames)


@torch.inference_mode()
def continue_reference_codes(
    model,
    input_ids,
    reference_codes,
    seed,
    max_audio_frames,
    device,
    cfg_scale,
    top_k,
):
    """Teacher-force encoded audio as an LM prefix, then sample the following frames."""
    if reference_codes.ndim != 2 or reference_codes.shape[0] == 0 or reference_codes.shape[1] != 8:
        raise ValueError("reference_codes must have shape [frames, 8]")
    if not 1 <= max_audio_frames <= MAX_AUDIO_FRAMES - reference_codes.shape[0]:
        raise ValueError("continuation frames exceed the MiniMax Music3 audio-token limit")

    prompt_tokens = int(input_ids.shape[1])
    if prompt_tokens > MAX_PROMPT_TOKENS:
        raise ValueError(f"MiniMax Music3 prompt has {prompt_tokens} tokens; maximum is {MAX_PROMPT_TOKENS}")
    input_ids = input_ids.to(device)
    reference_codes = reference_codes.to(device=device, dtype=torch.long)
    execution_dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
    unconditioned = input_ids.clone()
    from comfy.ldm.minimax_music.prompt import SPECIAL_TOKEN_IDS

    unconditioned[:, 1:-2] = SPECIAL_TOKEN_IDS["<|audio_cfg|>"]
    text_ids = torch.cat((input_ids, unconditioned), dim=0)

    def embed_text(token_ids):
        if model.model.pruned_embedding:
            return model.model.embed_tokens_prefill(token_ids, out_dtype=execution_dtype)
        return model.model.embed_tokens(token_ids, out_dtype=execution_dtype)

    cache_capacity = prompt_tokens + reference_codes.shape[0] + max_audio_frames + 2
    past = model.model.init_kv_cache(2, cache_capacity, device, execution_dtype)
    output = model.model(None, embeds=embed_text(text_ids), past_key_values=past, dtype=execution_dtype)
    last_hidden, past = output[0][:, -1], output[2]

    from comfy.ldm.minimax_music.ar import derive_seed

    generator = torch.Generator(device=device).manual_seed(derive_seed(seed, "ar"))
    vocab_mask = None
    if not model.model.pruned_lm_head:
        vocab_mask = torch.ones(model.model.vocab_size, dtype=torch.bool, device=device)
        vocab_mask[AUDIO_CODE_OFFSET : AUDIO_CODE_OFFSET + 16384] = False
        vocab_mask[SPECIAL_TOKEN_IDS["<|audio_end|>"]] = False

    warmup_c0, warmup_or_stop, stop_token = model._sample_c0(last_hidden, cfg_scale, top_k, generator, vocab_mask)
    if int(warmup_or_stop.item()) == stop_token:
        raise ValueError("the selected seed ended during the required AR warm-up frame")
    warmup_c0 = warmup_c0.repeat(2)
    warmup_embed = model._embed_c0(warmup_c0, execution_dtype)
    warmup: dict[str, torch.Tensor] = {}

    def warmup_core():
        warmup["codes"], _ = model._depth_codes(
            last_hidden,
            warmup_c0,
            warmup_embed,
            generator,
            execution_dtype,
            cfg_scale,
            top_k,
        )

    _run_depth(model, device, execution_dtype, warmup_core)
    feedback = model._embed_audio_frame(warmup["codes"], execution_dtype)
    output = model.model(None, embeds=feedback, past_key_values=past, dtype=execution_dtype)
    last_hidden, past = output[0][:, -1], output[2]

    progress = comfy.utils.ProgressBar(reference_codes.shape[0] + max_audio_frames)
    for frame_index, frame_codes in enumerate(reference_codes):
        comfy.model_management.throw_exception_if_processing_interrupted()
        feedback_codes = frame_codes.unsqueeze(0).repeat(2, 1)
        prefix: dict[str, torch.Tensor] = {}

        def prefix_core(prefix=prefix, feedback_codes=feedback_codes):
            prefix["feedback"] = model._embed_audio_frame(feedback_codes, execution_dtype)

        # The residual-code embedding shares Comfy's dynamic-VRAM group with the depth decoder.
        _run_depth(model, device, execution_dtype, prefix_core)
        output = model.model(None, embeds=prefix["feedback"], past_key_values=past, dtype=execution_dtype)
        last_hidden, past = output[0][:, -1], output[2]
        progress.update_absolute(frame_index + 1)

    frames = []
    for _ in range(max_audio_frames):
        comfy.model_management.throw_exception_if_processing_interrupted()
        c0, code_or_stop, stop_token = model._sample_c0(last_hidden, cfg_scale, top_k, generator, vocab_mask)
        if int(code_or_stop.item()) == stop_token:
            break
        c0 = c0.repeat(2)
        c0_embed = model._embed_c0(c0, execution_dtype)
        result: dict[str, torch.Tensor] = {}

        def depth_core(result=result, last_hidden=last_hidden, c0=c0, c0_embed=c0_embed):
            result["codes"], result["hidden"] = model._depth_codes(
                last_hidden,
                c0,
                c0_embed,
                generator,
                execution_dtype,
                cfg_scale,
                top_k,
            )

        _run_depth(model, device, execution_dtype, depth_core)
        frames.append(torch.cat((last_hidden[:1], result["hidden"]), dim=-1)[0].cpu())
        progress.update_absolute(reference_codes.shape[0] + len(frames))
        if len(frames) >= max_audio_frames:
            break
        feedback = model._embed_audio_frame(result["codes"], execution_dtype)
        output = model.model(None, embeds=feedback, past_key_values=past, dtype=execution_dtype)
        last_hidden, past = output[0][:, -1], output[2]

    if not frames:
        raise ValueError("MiniMax Music3 generated zero continuation frames")
    return torch.stack(frames)


_ORIGINAL_ENCODE_TOKEN_WEIGHTS = MiniMaxMusic3TEModel.encode_token_weights


def _encode_token_weights_with_reference(self, token_weight_pairs):
    reference_codes = token_weight_pairs.get("minimax_reference_codes")
    semantic_candidates = token_weight_pairs.get("minimax_reference_semantic_candidates")
    if reference_codes is not None:
        token_ids = [token for token, _ in token_weight_pairs["minimax_music3"][0]]
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        hidden = continue_reference_codes(
            self,
            input_ids,
            reference_codes,
            int(token_weight_pairs["seed"]),
            int(token_weight_pairs["max_audio_frames"]),
            self.execution_device,
            float(token_weight_pairs["cfg_scale"]),
            int(token_weight_pairs["top_k"]),
        )
        return hidden.unsqueeze(0), None, {}
    if semantic_candidates is None:
        return _ORIGINAL_ENCODE_TOKEN_WEIGHTS(self, token_weight_pairs)
    token_ids = [token for token, _ in token_weight_pairs["minimax_music3"][0]]
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    hidden = replay_reference_codes(
        self,
        input_ids,
        semantic_candidates,
        int(token_weight_pairs["seed"]),
        self.execution_device,
        float(token_weight_pairs["cfg_scale"]),
        int(token_weight_pairs["top_k"]),
        int(token_weight_pairs["minimax_reference_interval"]),
    )
    return hidden.unsqueeze(0), None, {}


if not getattr(MiniMaxMusic3TEModel, "_simpletuner_reference_patch", False):
    MiniMaxMusic3TEModel.encode_token_weights = _encode_token_weights_with_reference
    MiniMaxMusic3TEModel._simpletuner_reference_patch = True


class MiniMaxMusic3RVQReferenceEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        encoders = [
            name for name in folder_paths.get_filename_list(ENCODER_FOLDER) if name.lower().endswith(".safetensors")
        ]
        dav_files = [name for name in folder_paths.get_filename_list("vae") if name.lower().endswith((".pth", ".pt"))]
        return {"required": {"encoder": (encoders,), "dav": (dav_files,)}}

    RETURN_TYPES = ("MINIMAX_MUSIC3_RVQ_REFERENCE_ENCODER",)
    RETURN_NAMES = ("reference_encoder",)
    FUNCTION = "load"
    CATEGORY = "loaders/minimax music"

    def load(self, encoder, dav):
        encoder_path = Path(folder_paths.get_full_path_or_raise(ENCODER_FOLDER, encoder))
        config_path = encoder_path.with_suffix(".json")
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing RVQ encoder config next to weights: {config_path.name}")
        dav_path = folder_paths.get_full_path_or_raise("vae", dav)
        return (MiniMaxMusic3ReferenceAdapter.from_files(encoder_path, config_path, dav_path),)


class MiniMaxMusic3ReferenceAudioEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "reference_encoder": ("MINIMAX_MUSIC3_RVQ_REFERENCE_ENCODER",),
                "audio": ("AUDIO",),
                "caption": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "lyrics": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "reference_interval": ("INT", {"default": DEFAULT_REFERENCE_INTERVAL, "min": 1, "max": 10, "step": 1}),
            },
            "optional": {
                "cfg_scale": ("FLOAT", {"default": CFG_SCALE, "min": 0.0, "max": 100.0, "step": 0.1}),
                "top_k": ("INT", {"default": CFG_TOP_K, "min": 1, "max": 16384}),
                "mode": (
                    [REFERENCE_MODE, CONTINUATION_MODE],
                    {
                        "default": REFERENCE_MODE,
                        "tooltip": "Reference constrains a same-length rollout; continuation uses the encoded audio as an LM prefix.",
                    },
                ),
                "continuation_seconds": (
                    "FLOAT",
                    {
                        "default": DEFAULT_CONTINUATION_SECONDS,
                        "min": 1.0 / AUDIO_FRAMES_PER_SECOND,
                        "max": MAX_AUDIO_FRAMES / AUDIO_FRAMES_PER_SECOND,
                        "step": 1.0 / AUDIO_FRAMES_PER_SECOND,
                        "tooltip": "Maximum length of the newly generated segment in continuation mode.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    FUNCTION = "encode"
    CATEGORY = "conditioning/minimax music"

    def encode(
        self,
        clip,
        reference_encoder,
        audio,
        caption,
        lyrics,
        seed,
        reference_interval=DEFAULT_REFERENCE_INTERVAL,
        cfg_scale=CFG_SCALE,
        top_k=CFG_TOP_K,
        mode=REFERENCE_MODE,
        continuation_seconds=DEFAULT_CONTINUATION_SECONDS,
    ):
        encoder_device = comfy.model_management.get_torch_device()
        if mode == REFERENCE_MODE:
            codes, semantic_candidates = reference_encoder.predict_codes_with_semantic_candidates(
                audio["waveform"],
                int(audio["sample_rate"]),
                semantic_top_k=REFERENCE_CANDIDATE_COUNT,
                device=encoder_device,
            )
            max_audio_frames = codes.shape[0]
        elif mode == CONTINUATION_MODE:
            codes = reference_encoder.predict_codes(
                audio["waveform"],
                int(audio["sample_rate"]),
                device=encoder_device,
            )
            semantic_candidates = None
            max_audio_frames = continuation_frame_count(codes.shape[0], continuation_seconds)
        else:
            raise ValueError(f"unknown reference mode: {mode!r}")

        tokens = clip.tokenize(
            caption,
            lyrics=lyrics,
            seed=seed,
            max_audio_frames=max_audio_frames,
            cfg_scale=cfg_scale,
            top_k=top_k,
        )
        if mode == CONTINUATION_MODE:
            tokens["minimax_reference_codes"] = codes
        else:
            tokens["minimax_reference_semantic_candidates"] = semantic_candidates
            tokens["minimax_reference_interval"] = reference_interval
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        for cond in conditioning:
            hidden = cond[0]
            cond[1]["conditioning_scale"] = torch.ones(
                (hidden.shape[0], 1, 1),
                device=hidden.device,
                dtype=hidden.dtype,
            )
        return conditioning, conditioning[0][0].shape[1] / AUDIO_FRAMES_PER_SECOND


NODE_CLASS_MAPPINGS = {
    "MiniMaxMusic3RVQReferenceEncoderLoader": MiniMaxMusic3RVQReferenceEncoderLoader,
    "MiniMaxMusic3ReferenceAudioEncode": MiniMaxMusic3ReferenceAudioEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxMusic3RVQReferenceEncoderLoader": "MiniMax Music3 RVQ Reference Encoder Loader",
    "MiniMaxMusic3ReferenceAudioEncode": "MiniMax Music3 Reference Audio Encode",
}
