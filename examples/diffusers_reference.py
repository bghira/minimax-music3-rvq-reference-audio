#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch
from diffusers import ModularPipeline

from minimax_music3_reference_adapter import (
    MiniMaxMusic3ReferenceAdapter,
    install_diffusers_reference_adapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MiniMax Music 3 audio with periodic RVQ reference constraints"
    )
    parser.add_argument("reference_audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--lyrics-file", type=Path, required=True)
    parser.add_argument("--reference-interval", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    install_diffusers_reference_adapter()

    pipeline = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-Music3")
    pipeline.load_components(dtype=torch.bfloat16)
    pipeline.to(args.device)

    adapter = MiniMaxMusic3ReferenceAdapter.from_pretrained()
    audio, sample_rate = sf.read(args.reference_audio, always_2d=True)
    waveform = torch.from_numpy(audio.T).float()
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    frame_hiddens, _ = adapter.encode_reference(
        pipeline,
        waveform,
        sample_rate,
        prompt=args.prompt,
        lyrics=args.lyrics_file.read_text(encoding="utf-8"),
        generator=generator,
        device=args.device,
        reference_interval=args.reference_interval,
    )
    result = pipeline(
        frame_hiddens=frame_hiddens,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        num_inference_steps=args.num_inference_steps,
        output_type="pt",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, result.audios[0].float().cpu().T.numpy(), pipeline.sampling_rate)


if __name__ == "__main__":
    main()
