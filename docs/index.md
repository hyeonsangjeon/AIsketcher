# One sketch. Many directions. One replayable decision.

AIsketcher is a model-independent Python toolkit for seed scouting, controlled
variation, and reproducible visual studies—with restored classic Canny quality,
native Apple Silicon MLX, and a zero-dependency stdio MCP server.

```text
prepare → explore → pick → vary → export → replay
```

[Try it now](getting-started.md){ .md-button .md-button--primary }
[한국어 빠른 시작](ko/quickstart.md){ .md-button }
[Apple Silicon MLX](guides/mlx-apple-silicon.md){ .md-button }
[MCP server](guides/mcp.md){ .md-button }
[Choose a model](models/choosing-a-model.md){ .md-button }

[![18-second animated AIsketcher v0.5 demo showing Prepare, 4-Seed Scout, Structure-Locked Vary, Strict Replay, and MCP](assets/aisketcher-v05-demo.gif)](assets/aisketcher-v05-demo.gif)

*18-second walkthrough built from real Apple M6 outputs: Prepare → 4-Seed Scout
→ Structure-Locked Vary → Strict Replay + MCP.*

[![Actual AIsketcher Studio with a source sketch, selected result, four directions, and recorded settings](assets/aisketcher-studio-heritage-fixed-seed-en.jpg)](assets/aisketcher-studio-heritage-fixed-seed-en.jpg)

*Actual local Studio with a bundled, hash-verified study. The source, four
outputs, selected seed, recipe, and manifest are included in the package. No
model is downloaded for this view.*

## See the value before downloading a model

```bash
pip install aisketcher
aisketcher try
```

The command opens a bilingual interactive tour on `127.0.0.1` using only the
base package and Python standard library. It loads no Torch, Gradio, Diffusers,
MLX, or model weights and sends no telemetry.

## Built for decisions, not isolated images

| Stage | Design question | Recorded evidence |
| --- | --- | --- |
| Prepare | Is this input usable as structure? | normalized source, control, diagnostics |
| Explore | Which directions are worth seeing? | intent, resolved recipe, candidate seeds |
| Pick | Which candidate becomes the parent? | selection and technical observations |
| Vary | What may change and what stays locked? | parent ID, strength, constraints |
| Export | Can another person inspect the work? | images, contact sheet, manifest, hashes |
| Replay | Can the run be reconstructed honestly? | model revision, runtime, drift report |

## Model roles are explicit

**Restored Classic Structure (`dreamshaper-canny@1`)** replaces raw
`sdxl-base-1.0` with pinned `Lykon/dreamshaper-8` +
`lllyasviel/sd-controlnet-canny` (3.58 GB) for vivid sketch-to-illustration
line locking on Apple Silicon MPS and CUDA.

**Apple Silicon MLX (`mlx-flux2-klein-edit@1`)** runs four-step Apache-2.0
`FLUX.2 Klein 4B` natively on Apple Silicon Metal 4 without CUDA (4-bit default
or 8-bit option). See measured Apple M6 numbers in the
[Apple Silicon MLX guide](guides/mlx-apple-silicon.md).

**Aesthetic XL (`juggernaut-xl-canny@1`)** pairs `RunDiffusion/Juggernaut-XL-v9`
with SDXL Canny ControlNet for high-resolution Canny studies, while
**Fast Edit (`flux2-klein-edit@1`)** serves CUDA reference-image editing and
`sdxl-canny-lite@1` / `sdxl-canny@1` remain pinned for legacy replay. Z-Image
Union and Qwen Image Edit remain named candidates until they pass the published
multi-input, four-seed [benchmark gate](models/choosing-a-model.md#the-default-model-gate).

## Drive AIsketcher from coding and design agents (MCP)

Run `aisketcher mcp --workspace-dir .` to expose all 6 study and replay tools
over zero-dependency JSON-RPC 2.0 stdio for Claude Code, Codex CLI, and Copilot
CLI. Read the [MCP server guide](guides/mcp.md).

## A backend can change without losing the study

The package separates a small generation `Backend` protocol from the study
around it. A local Diffusers model, native Apple Silicon MLX backend, hosted
API, cloud endpoint, or in-house pipeline can all return candidates while
AIsketcher preserves the same seed, lineage, manifest, and replay contract.

!!! warning "Artwork has a separate license"

    Code and documentation text are MIT licensed. Drawings and sample images
    are not. Read the project’s
    [artwork notice](https://github.com/hyeonsangjeon/AIsketcher/blob/main/ARTWORK_LICENSE.md)
    before using a visual asset.

## Release status

Version 0.5.0 is the current release source. Read the
[0.5.0 release notes](releases/0.5.0.md) and [changelog](changelog.md) for
visual quality restoration, Apple M6 MLX benchmarks, and MCP server details.
Versioned GitHub Releases publish the same immutable README to
[PyPI](https://pypi.org/project/AIsketcher/) through Trusted Publishing, and
merges to `main` automatically rebuild this documentation site after strict
docs checks pass.
