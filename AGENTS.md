# AGENTS.md

## Project identity

- Repository: `minimax-music3-rvq-reference-audio`.
- Encoder weights: `SimpleTuner/open-rvq-encoder-minimax-music3` on Hugging Face.
- Purpose: experimental reference-audio conditioning for MiniMax Music 3 through substitute RVQ codes.
- The implementation periodically restricts semantic `c0` sampling to the encoder's top-five candidates.
- This is not a trained cover model or a general audio-to-audio system.

## Invariants

- Reference input is resampled to 44,100 Hz.
- DAV hop is 512 waveform samples.
- MiniMax code frames are 25 Hz and carry eight codebooks.
- Only semantic codebook `c0` is constrained. MiniMax generates acoustic books `c1` through `c7`.
- Candidate count is five. Supported reference intervals are 1 through 10; the tested default is 5.
- Encoder v4 uses autoregressive acoustic depth and is the recommended checkpoint.
- `offload_after=False` keeps DAV and RVQ modules resident for batch precomputation.

## Layout

- `minimax_music3_reference_adapter.py`: encoder models, DAV encoding, constrained rollout, and Diffusers patch.
- `comfyui_open_rvq/`: ComfyUI implementation.
- `examples/diffusers_reference.py`: runnable Diffusers path.
- `experiments/`: reference-feedback benchmark and semantic-confidence diagnostics.
- `tests/`: `unittest` CPU contracts.

## Development rules

- Keep this repository independent of SimpleTuner imports.
- Keep encoder weights in the Hugging Face collection; do not add them to Git.
- Do not broaden the candidate count or interval contract without testing both Diffusers and ComfyUI paths.
- Do not describe periodic token constraints as reliable style transfer or cover generation.
- Use `python -m unittest discover -s tests -v` for unit tests.
- Never commit or push unless explicitly requested.

## Public text privacy

Never publish local machine identity, absolute local paths, private infrastructure paths, raw terminal output, or
co-author trailers containing personal names or email addresses.
