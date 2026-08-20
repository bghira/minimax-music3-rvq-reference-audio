# Copyright 2026 SimpleTuner contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Quantify how in-distribution a reference recording is for the RVQ encoder.

Runs the encoder on one or more audio files and reports, per file:

- per-head mean max-softmax confidence (semantic + 7 acoustic);
- semantic top-1 margin (p1 - p2), the sharpest OOD indicator;
- semantic code entropy over the track vs. uniform;
- window-seam agreement: codes are predicted twice, offset by half a window,
  and compared on the overlap (low agreement = dialect instability).

Compare a held-out corpus track (expected confident) against a real recording.
A confidence collapse on the real file confirms the domain gap without running
the language model at all.

Usage:
  python diagnose_reference_confidence.py \
      --encoder encoders/minimax_music3_rvq_encoder_v4_169m_autoregressive_depth_recommended.safetensors \
      --dav /path/to/dav.pth \
      reference_a.flac [reference_b.wav ...]
"""

from __future__ import annotations

import argparse
import math
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F

from minimax_music3_reference_adapter import (
    SAMPLE_RATE,
    MiniMaxMusic3ReferenceAdapter,
    build_pool_matrix,
    frame_latent_starts,
)


def _load_audio(path: str) -> tuple[torch.Tensor, int]:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(audio.T).contiguous(), int(sample_rate)


@torch.inference_mode()
def _windowed_logit_stats(
    adapter: MiniMaxMusic3ReferenceAdapter,
    waveform: torch.Tensor,
    sample_rate: int,
    device: torch.device,
    *,
    stride_divisor: int = 2,
) -> dict:
    waveform = adapter._resample(waveform, sample_rate)
    adapter.dav_encoder.to(device=device, dtype=torch.float32)
    latents = adapter.dav_encoder(waveform.unsqueeze(0).to(device=device, dtype=torch.float32))[0].cpu()
    adapter.dav_encoder.to("cpu")

    frame_rate_num = 25
    frame_count = int(waveform.shape[-1] * frame_rate_num // SAMPLE_RATE)
    bounds = frame_latent_starts(frame_count)
    while frame_count and bounds[-1] > latents.shape[-1]:
        frame_count -= 1
        bounds = frame_latent_starts(frame_count)
    window = adapter.rvq_encoder.config.max_position_embeddings
    stride = max(window // stride_divisor, 1)
    if frame_count < window:
        raise ValueError(f"need at least {window} frames ({window / 25.0:.1f}s), got {frame_count}")

    adapter.rvq_encoder.to(device=device, dtype=torch.float32)
    starts = sorted({*range(0, frame_count - window + 1, stride), frame_count - window})
    num_heads = len(adapter.rvq_encoder.config.codebook_vocab_sizes)
    per_head_conf: list[list[float]] = [[] for _ in range(num_heads)]
    semantic_margins: list[float] = []
    codes_by_start: dict[int, torch.Tensor] = {}
    semantic_counts: dict[int, int] = {}

    for frame_start in starts:
        local_bounds = bounds[frame_start : frame_start + window + 1]
        window_latents = latents[:, local_bounds[0] : local_bounds[-1]].transpose(0, 1)
        pool = build_pool_matrix(local_bounds)
        logits = adapter.rvq_encoder(
            window_latents.unsqueeze(0).to(device=device, dtype=torch.float32),
            pool.unsqueeze(0).to(device),
        )
        stacked_codes = []
        for head_index, head_logits in enumerate(logits):
            probs = F.softmax(head_logits[0].float(), dim=-1)
            top2 = probs.topk(2, dim=-1).values
            per_head_conf[head_index].extend(top2[:, 0].tolist())
            if head_index == 0:
                semantic_margins.extend((top2[:, 0] - top2[:, 1]).tolist())
                for code in probs.argmax(dim=-1).tolist():
                    semantic_counts[code] = semantic_counts.get(code, 0) + 1
            stacked_codes.append(head_logits[0].argmax(dim=-1))
        codes_by_start[frame_start] = torch.stack(stacked_codes, dim=-1).cpu()
    adapter.rvq_encoder.to("cpu")

    agree_frames = 0
    agree_semantic = 0
    agree_all = 0
    ordered = sorted(codes_by_start)
    for left, right in pairwise(ordered):
        overlap = left + window - right
        if overlap <= 0:
            continue
        a = codes_by_start[left][-overlap:]
        b = codes_by_start[right][:overlap]
        agree_frames += overlap
        agree_semantic += int((a[:, 0] == b[:, 0]).sum())
        agree_all += int((a == b).all(dim=-1).sum())

    total = sum(semantic_counts.values())
    entropy = -sum((c / total) * math.log(c / total) for c in semantic_counts.values())
    return {
        "frames": frame_count,
        "per_head_confidence": [sum(vals) / len(vals) for vals in per_head_conf],
        "semantic_margin": sum(semantic_margins) / len(semantic_margins),
        "semantic_unique_codes": len(semantic_counts),
        "semantic_entropy_nats": entropy,
        "semantic_entropy_uniform": math.log(16384),
        "seam_semantic_agreement": agree_semantic / agree_frames if agree_frames else float("nan"),
        "seam_full_stack_agreement": agree_all / agree_frames if agree_frames else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "audio", nargs="+", help="Audio files to analyze (compare a corpus track vs. a real recording)."
    )
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--dav", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder_path = Path(args.encoder)
    adapter = MiniMaxMusic3ReferenceAdapter.from_files(encoder_path, encoder_path.with_suffix(".json"), args.dav)

    for path in args.audio:
        waveform, sample_rate = _load_audio(path)
        stats = _windowed_logit_stats(adapter, waveform, sample_rate, device)
        print(f"\n== {path} ({stats['frames']} frames, {stats['frames'] / 25.0:.1f}s)")
        confidences = ", ".join(f"h{i}={value:.3f}" for i, value in enumerate(stats["per_head_confidence"]))
        print(f"  mean top-1 confidence: {confidences}")
        print(f"  semantic top-1 margin: {stats['semantic_margin']:.3f}")
        print(
            f"  semantic diversity: {stats['semantic_unique_codes']} unique codes, "
            f"entropy {stats['semantic_entropy_nats']:.2f} nats (uniform={stats['semantic_entropy_uniform']:.2f})"
        )
        print(
            f"  half-window seam agreement: semantic {stats['seam_semantic_agreement']:.1%}, "
            f"full 8-book stack {stats['seam_full_stack_agreement']:.1%}"
        )


if __name__ == "__main__":
    main()
