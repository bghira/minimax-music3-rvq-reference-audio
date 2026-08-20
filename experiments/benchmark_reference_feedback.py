#!/usr/bin/env python3
# Copyright 2026 SimpleTuner contributors
# Licensed under the Apache License, Version 2.0

from __future__ import annotations

import argparse
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
from diffusers import ModularPipeline
from safetensors.torch import load_file, save_file

from minimax_music3_reference_adapter import (
    AUDIO_CODE_OFFSET,
    _embed_official_codes,
    build_text_ids,
    install_diffusers_reference_adapter,
    rollout_codes_diffusers,
)


@dataclass(frozen=True)
class Mode:
    name: str
    reference_interval: int | None = None
    reference_strength: float = 0.0
    prefix_frames: int = 0


MODES = (
    Mode("free"),
    Mode("reference_prefix_5s", prefix_frames=125),
    Mode("exact_c0_interval_5", reference_interval=5),
    Mode("reference_feedback_025", reference_strength=0.25),
    Mode("reference_feedback_050", reference_strength=0.50),
    Mode("reference_feedback_075", reference_strength=0.75),
    Mode("reference_feedback_100", reference_strength=1.00),
)


def load_record(path: Path, output_dir: Path, max_seconds: float) -> tuple[dict[str, Any], torch.Tensor]:
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        jobs = [job for job in manifest["jobs"] if job["status"] == "succeeded"]
        if len(jobs) != 1:
            raise ValueError(f"Expected one successful record in {path}, found {len(jobs)}")
        metadata = jobs[0]
        tensor_path = output_dir / "source_prediction.safetensors"
        tensor_path.write_bytes(archive.read(metadata["tensor_file"]))
        (output_dir / "reference.flac").write_bytes(archive.read(metadata["audio_file"]))
    codes = load_file(str(tensor_path))["codes"].long()
    frame_count = min(metadata["emitted_frames"], int(max_seconds * metadata["frame_rate"]), codes.shape[0] - 1)
    if frame_count < 2:
        raise ValueError("The selected record does not contain enough emitted frames")
    metadata = {**metadata, "benchmark_frames": frame_count}
    (output_dir / "source_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return metadata, codes[: frame_count + 1]


@torch.inference_mode()
def replay_generated_hiddens(pipeline, trace, prompt: str, lyrics: str) -> torch.Tensor:
    language_model = pipeline.language_model
    depth_decoder = pipeline.rvq_depth_decoder
    device = next(language_model.parameters()).device
    text_ids = build_text_ids(pipeline.tokenizer, prompt, lyrics, device)
    text_output = language_model.model(
        inputs_embeds=language_model.model.embed_tokens(text_ids),
        use_cache=True,
    )
    past = text_output.past_key_values
    codes = torch.cat((trace.warmup_feedback_codes, trace.generated_codes), dim=0).to(device)
    feedback = _embed_official_codes(language_model, depth_decoder, codes[:-1])
    hidden_parts = []
    for start in range(0, feedback.shape[0], 256):
        embeds = feedback[start : start + 256].unsqueeze(0).repeat(2, 1, 1)
        output = language_model.model(inputs_embeds=embeds, past_key_values=past, use_cache=True)
        past = output.past_key_values
        hidden_parts.append(output.last_hidden_state)
    hidden = torch.cat(hidden_parts, dim=1)[0]
    emitted = codes[1:]
    sequence = [
        depth_decoder.projection(hidden).unsqueeze(1),
        depth_decoder.projection(language_model.model.embed_tokens(emitted[:, 0] + AUDIO_CODE_OFFSET)).unsqueeze(1),
    ]
    depth_parts = []
    for codebook in range(7):
        depth_hidden = depth_decoder(torch.cat(sequence, dim=1))[:, -1]
        depth_parts.append(depth_hidden)
        if codebook < 6:
            embedding = depth_decoder.audio_embeddings(emitted[:, codebook + 1] + codebook * 1024)
            sequence.append(depth_decoder.projection(embedding).unsqueeze(1))
    return torch.cat((hidden, torch.cat(depth_parts, dim=-1)), dim=-1).unsqueeze(0).cpu()


def mode_mask(mode: Mode, frame_count: int) -> torch.Tensor | None:
    if not mode.prefix_frames:
        return None
    mask = torch.zeros(frame_count, dtype=torch.bool)
    mask[: min(mode.prefix_frames, frame_count - 1)] = True
    return mask


def mode_metrics(mode: Mode, frame_count: int) -> dict[str, Any]:
    constrained_frames = (
        len(range(0, frame_count, mode.reference_interval)) if mode.reference_interval is not None else 0
    )
    return {
        "semantic_constraint_interval": mode.reference_interval,
        "semantic_constraint_fraction": round(constrained_frames / frame_count, 6),
        "requested_reference_strength": mode.reference_strength,
        "reference_prefix_frames": min(mode.prefix_frames, max(frame_count - 1, 0)),
    }


def trace_metrics(trace, reference_codes: torch.Tensor, replayed: torch.Tensor, elapsed: float) -> dict[str, Any]:
    generated = trace.generated_codes
    cosine = F.cosine_similarity(trace.frame_hiddens.float(), replayed.float(), dim=-1).flatten()
    agreement = (generated == reference_codes).float().mean(dim=0)
    return {
        "ar_seconds": round(elapsed, 3),
        "reference_feedback_fraction": round(trace.reference_feedback.float().mean().item(), 6),
        "semantic_reference_top1": round(agreement[0].item(), 6),
        "acoustic_reference_top1": round(agreement[1:].mean().item(), 6),
        "per_codebook_reference_top1": [round(value, 6) for value in agreement.tolist()],
        "hidden_self_replay_cosine_mean": round(cosine.mean().item(), 6),
        "hidden_self_replay_cosine_p05": round(torch.quantile(cosine, 0.05).item(), 6),
        "hidden_self_replay_cosine_min": round(cosine.min().item(), 6),
    }


def place_components(pipeline, ar_device: torch.device, render_device: torch.device) -> None:
    pipeline.language_model.to(ar_device)
    pipeline.rvq_depth_decoder.to(ar_device)
    pipeline.condition_encoder.to(render_device)
    pipeline.transformer.to(render_device)
    pipeline.vocoder.to(render_device)
    for name in ("language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder"):
        getattr(pipeline, name).eval()


def audio_health(audio: torch.Tensor) -> dict[str, float]:
    values = audio.float()
    return {
        "audio_rms": round(values.square().mean().sqrt().item(), 6),
        "audio_peak": round(values.abs().max().item(), 6),
        "audio_clipped_fraction": round((values.abs() >= 0.999).float().mean().item(), 8),
        "audio_near_silence_fraction": round((values.abs() < 1e-4).float().mean().item(), 8),
    }


def render_traces(
    pipeline, traces: dict[str, Any], output_dir: Path, steps: int, seed: int
) -> dict[str, dict[str, float]]:
    language_model = pipeline.language_model
    depth_decoder = pipeline.rvq_depth_decoder
    pipeline.language_model = None
    pipeline.rvq_depth_decoder = None
    render_metrics = {}
    try:
        if pipeline._execution_device != pipeline.transformer.device:
            raise RuntimeError("Renderer components are not the pipeline execution-device anchor")
        for name, trace in traces.items():
            torch.cuda.reset_peak_memory_stats(pipeline.transformer.device)
            started = time.perf_counter()
            result = pipeline(
                frame_hiddens=trace.frame_hiddens,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                num_inference_steps=steps,
                output_type="pt",
            )
            render_metrics[name] = {
                "render_seconds": round(time.perf_counter() - started, 3),
                "render_peak_vram_gib": round(torch.cuda.max_memory_allocated(pipeline.transformer.device) / 2**30, 3),
                **audio_health(result.audios[0]),
            }
            audio = result.audios[0].float().cpu().T.numpy()
            sf.write(output_dir / f"{name}.flac", audio, pipeline.sampling_rate)
    finally:
        pipeline.language_model = language_model
        pipeline.rvq_depth_decoder = depth_decoder
    return render_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MiniMax Music 3 reference-feedback rollouts")
    parser.add_argument("--record-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="MiniMaxAI/MiniMax-Music3")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--prompt")
    parser.add_argument("--lyrics-file", type=Path)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ar-device", default="cuda:0")
    parser.add_argument("--render-device", default="cuda:1")
    parser.add_argument("--modes", nargs="*", choices=[mode.name for mode in MODES])
    parser.add_argument("--skip-render", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata, stored_codes = load_record(args.record_zip, args.output_dir, args.max_seconds)
    prompt = args.prompt or metadata["prompt"]
    lyrics = args.lyrics_file.read_text(encoding="utf-8") if args.lyrics_file else metadata["lyrics"]
    emitted_codes = stored_codes[1:]
    exact_candidates = emitted_codes[:, :1].repeat(1, 5)
    install_diffusers_reference_adapter()
    pipeline = ModularPipeline.from_pretrained(args.model_id)
    pipeline.load_components(dtype=torch.bfloat16)
    place_components(pipeline, torch.device(args.ar_device), torch.device(args.render_device))
    selected = [mode for mode in MODES if not args.modes or mode.name in args.modes]
    traces = {}
    metrics = {
        "record": metadata,
        "model_id": args.model_id,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "prompt": prompt,
        "lyrics": lyrics,
        "ar_device": args.ar_device,
        "render_device": args.render_device,
        "component_devices": {
            name: str(getattr(pipeline, name).device)
            for name in ("language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder")
        },
        "modes": {},
    }
    for mode in selected:
        torch.cuda.reset_peak_memory_stats(torch.device(args.ar_device))
        started = time.perf_counter()
        trace = rollout_codes_diffusers(
            pipeline,
            emitted_codes,
            exact_candidates,
            prompt=prompt,
            lyrics=lyrics,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
            feedback_generator=torch.Generator(device="cpu").manual_seed(args.seed + 1),
            reference_interval=mode.reference_interval,
            reference_strength=mode.reference_strength,
            reference_feedback_mask=mode_mask(mode, emitted_codes.shape[0]),
            reference_warmup_codes=stored_codes[0],
        )
        elapsed = time.perf_counter() - started
        replayed = replay_generated_hiddens(pipeline, trace, prompt, lyrics)
        metrics["modes"][mode.name] = {
            **mode_metrics(mode, emitted_codes.shape[0]),
            **trace_metrics(trace, emitted_codes, replayed, elapsed),
        }
        metrics["modes"][mode.name]["ar_peak_vram_gib"] = round(
            torch.cuda.max_memory_allocated(torch.device(args.ar_device)) / 2**30, 3
        )
        save_file(
            {
                "generated_codes": trace.generated_codes,
                "reference_feedback": trace.reference_feedback,
                "warmup_feedback_codes": trace.warmup_feedback_codes,
            },
            str(args.output_dir / f"{mode.name}.safetensors"),
        )
        traces[mode.name] = trace
        (args.output_dir / "results.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    if not args.skip_render:
        render_metrics = render_traces(
            pipeline,
            traces,
            args.output_dir,
            args.num_inference_steps,
            args.seed,
        )
        for name, values in render_metrics.items():
            metrics["modes"][name].update(values)
    (args.output_dir / "results.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
