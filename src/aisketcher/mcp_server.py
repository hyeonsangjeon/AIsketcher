"""Zero-dependency MCP stdio JSON-RPC 2.0 server for AIsketcher.

Exposes AIsketcher's sketch preparation, seed exploration, candidate variation,
manifest inspection, and deterministic replay workflows over Model Context
Protocol (MCP) newline-delimited JSON-RPC stdio transport using only the Python
standard library and AIsketcher core.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from PIL import Image

from . import __version__
from .backends import Backend, DiffusersBackend, FakeBackend
from .controls import image_sha256, prepare
from .errors import (
    AIsketcherError,
    IntegrityError,
    OptionalDependencyError,
    ReplayError,
    ValidationError,
)
from .manifest import canonical_sha256, load_manifest, verify_manifest_files
from .models import (
    MAX_GENERATION_DIMENSION,
    MAX_GENERATION_PIXELS,
    MAX_SOURCE_PIXELS,
    Candidate,
    CannyConfig,
    Intent,
    PreparationDiagnostics,
    PreparedSketch,
    Recipe,
    ReplayMode,
    ResolvedRecipe,
    SeedMode,
    SeedPlan,
    StructureMode,
    TechnicalScores,
    VariationStrength,
)
from .presets import PresetManager, get_preset
from .studio import Studio

MCP_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26")

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_MAX_SEED = (1 << 63) - 1
_CONFIG_BACKENDS = frozenset({"auto", "fake", "diffusers", "mlx"})
_RUNTIME_BACKENDS = frozenset(
    {"auto", "fake", "diffusers", "mlx", "mlx-flux2-klein", "flux2-klein"}
)
_VALID_DEVICES = frozenset({"auto", "cuda", "mps", "mlx", "cpu"})


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """Configuration for the AIsketcher MCP stdio server."""

    default_preset: str = "dreamshaper-canny@1"
    default_backend: str = "auto"
    cache_dir: Path | str | None = None
    workspace_dir: Path | str | None = None
    allow_downloads: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        preset = get_preset(self.default_preset).name
        object.__setattr__(self, "default_preset", preset)

        backend = self.default_backend.strip().lower()
        if backend not in _CONFIG_BACKENDS:
            raise ValidationError(
                "default_backend must be one of: auto, fake, diffusers, mlx"
            )
        object.__setattr__(self, "default_backend", backend)

        device = self.device.strip().lower()
        if device not in _VALID_DEVICES:
            raise ValidationError("device must be auto, cuda, mps, mlx, or cpu")
        object.__setattr__(self, "device", device)

        raw_allow: object = self.allow_downloads
        if not isinstance(raw_allow, bool):
            raise ValidationError("allow_downloads must be a boolean")

        if self.cache_dir is not None:
            cache_text = str(self.cache_dir)
            if not cache_text.strip() or "\x00" in cache_text:
                raise ValidationError("cache_dir must be a valid path")
            object.__setattr__(self, "cache_dir", Path(cache_text).expanduser())

        if self.workspace_dir is not None:
            workspace_text = str(self.workspace_dir)
            if not workspace_text.strip() or "\x00" in workspace_text:
                raise ValidationError("workspace_dir must be a valid path")
            resolved_workspace = Path(workspace_text).expanduser().resolve()
            if not resolved_workspace.exists() or not resolved_workspace.is_dir():
                raise ValidationError(
                    f"workspace_dir must be an existing directory: {self.workspace_dir}"
                )
            object.__setattr__(self, "workspace_dir", resolved_workspace)

    @property
    def cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir)

    @property
    def workspace_path(self) -> Path | None:
        if self.workspace_dir is None:
            return None
        return Path(self.workspace_dir)


def resolve_workspace_path(
    raw_path: str | Path,
    *,
    workspace_dir: Path | None,
    field_name: str = "path",
) -> Path:
    """Resolve a user-supplied path and enforce workspace containment when configured."""

    text = str(raw_path)
    if not text.strip() or "\x00" in text:
        raise ValidationError(f"{field_name} must be a non-empty valid path")
    candidate = Path(text).expanduser()
    if workspace_dir is None:
        return candidate.resolve()

    workspace_root = workspace_dir.resolve()
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} escapes the configured workspace directory"
        ) from exc
    return resolved


def _reject_unknown_arguments(args: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(args.keys()) - allowed)
    if unknown:
        raise ValidationError(f"Unknown argument(s): {', '.join(unknown)}")


def _require_str(
    args: Mapping[str, Any], key: str, *, allow_empty: bool = False
) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ValidationError(f"{key} must be a string")
    if not allow_empty and not value.strip():
        raise ValidationError(f"{key} cannot be empty")
    return value


def _optional_str(
    args: Mapping[str, Any],
    key: str,
    *,
    default: str | None = None,
    allow_empty: bool = False,
) -> str | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, str):
        raise ValidationError(f"{key} must be a string")
    if not allow_empty and not value.strip():
        raise ValidationError(f"{key} cannot be empty")
    return value


def _optional_int(
    args: Mapping[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(f"{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{key} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValidationError(f"{key} must be at most {maximum}")
    return value


def _optional_float(
    args: Mapping[str, Any],
    key: str,
    *,
    default: float | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{key} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValidationError(f"{key} must be finite")
    if minimum is not None and numeric < minimum:
        raise ValidationError(f"{key} must be at least {minimum:g}")
    if maximum is not None and numeric > maximum:
        raise ValidationError(f"{key} must be at most {maximum:g}")
    return numeric


def _optional_bool(
    args: Mapping[str, Any], key: str, *, default: bool = False
) -> bool:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, bool):
        raise ValidationError(f"{key} must be a boolean")
    return value


def _optional_int_list(args: Mapping[str, Any], key: str) -> list[int] | None:
    if key not in args or args[key] is None:
        return None
    value = args[key]
    if not isinstance(value, list):
        raise ValidationError(f"{key} must be a list of integers")
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValidationError(f"{key} entries must be integers")
        result.append(item)
    return result


def _build_canny_config(
    canny_low: int | None, canny_high: int | None
) -> CannyConfig | None:
    if canny_low is None and canny_high is None:
        return None
    if canny_low is None or canny_high is None:
        raise ValidationError("canny_low and canny_high must be provided together")
    return CannyConfig(low=canny_low, high=canny_high)


def _build_seed_plan(
    *,
    seed_mode: str,
    seed: int | None,
    seeds: list[int] | None,
    outputs: int,
    default_base_seed: int = 0,
) -> SeedPlan:
    try:
        resolved_mode = SeedMode(seed_mode)
    except ValueError as exc:
        raise ValidationError(
            "seed_mode must be scout, locked, or explicit"
        ) from exc

    if resolved_mode is SeedMode.SCOUT:
        if seeds is not None:
            raise ValidationError(
                "seeds is only valid when seed_mode is 'explicit'"
            )
        base_seed = default_base_seed if seed is None else seed
        return SeedPlan.scout(outputs, base_seed=base_seed)

    if resolved_mode is SeedMode.LOCKED:
        if seeds is not None:
            raise ValidationError(
                "seeds is only valid when seed_mode is 'explicit'"
            )
        if seed is None:
            raise ValidationError("seed is required when seed_mode is 'locked'")
        return SeedPlan.locked(seed)

    if seed is not None:
        raise ValidationError(
            "seed cannot be combined with seed_mode='explicit'; pass seeds instead"
        )
    if not seeds:
        raise ValidationError(
            "seeds must be a non-empty list of integers when seed_mode is 'explicit'"
        )
    plan = SeedPlan.explicit(seeds)
    plan.resolve(outputs)
    return plan


def _load_verified_rgb_image(path: Path, label: str) -> Image.Image:
    try:
        with Image.open(path) as opened:
            width, height = opened.size
            if (
                not 64 <= width <= MAX_GENERATION_DIMENSION
                or not 64 <= height <= MAX_GENERATION_DIMENSION
                or width % 8
                or height % 8
                or width * height > MAX_GENERATION_PIXELS
            ):
                raise ReplayError(
                    f"Manifest {label} image has unsafe dimensions {width}x{height}"
                )
            return opened.convert("RGB").copy()
    except ReplayError:
        raise
    except (OSError, Image.DecompressionBombError) as exc:
        raise ReplayError(f"Manifest {label} image is invalid") from exc


def _manifest_artifact_path(
    manifest_path: Path, manifest: Mapping[str, Any], key: str
) -> Path:
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ReplayError("Manifest files must be an object")
    descriptor = files.get(key)
    if not isinstance(descriptor, Mapping):
        raise ReplayError(f"Manifest is missing artifact {key!r}")
    relative = descriptor.get("path")
    if not isinstance(relative, str) or not relative:
        raise ReplayError(f"Manifest artifact {key!r} has an invalid path")
    return manifest_path.parent / Path(relative)


def _reconstruct_candidate_from_manifest(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    candidate_id: str | None = None,
    candidate_index: int | None = None,
) -> Candidate:
    if candidate_id is not None and candidate_index is not None:
        raise ValidationError(
            "Specify either candidate_id or candidate_index, not both"
        )

    recipe_value = manifest.get("recipe")
    if not isinstance(recipe_value, Mapping):
        raise ReplayError("Manifest recipe must be an object")
    if manifest.get("recipe_sha256") != canonical_sha256(recipe_value):
        raise IntegrityError("Manifest recipe hash mismatch")
    try:
        resolved_recipe = ResolvedRecipe.from_dict(
            recipe_value, backend=str(manifest.get("backend", "replay"))
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise ReplayError("Manifest resolved recipe is invalid") from exc

    raw_candidates = manifest.get("candidates")
    if (
        not isinstance(raw_candidates, list)
        or not raw_candidates
        or not all(isinstance(entry, Mapping) for entry in raw_candidates)
    ):
        raise ReplayError("Manifest candidates must be a non-empty list of objects")

    selected_entry: Mapping[str, Any] | None = None
    if candidate_id is not None:
        selected_entry = next(
            (entry for entry in raw_candidates if entry.get("id") == candidate_id),
            None,
        )
        if selected_entry is None:
            raise ValidationError(
                f"Unknown candidate_id {candidate_id!r} in manifest"
            )
    elif candidate_index is not None:
        if not 0 <= candidate_index < len(raw_candidates):
            raise ValidationError(
                f"candidate_index {candidate_index} is out of range "
                f"(0..{len(raw_candidates) - 1})"
            )
        selected_entry = raw_candidates[candidate_index]
    else:
        recorded_selection = manifest.get("selection")
        if isinstance(recorded_selection, str) and recorded_selection:
            selected_entry = next(
                (
                    entry
                    for entry in raw_candidates
                    if entry.get("id") == recorded_selection
                ),
                None,
            )
        if selected_entry is None:
            selected_entry = raw_candidates[0]

    source_descriptor = manifest.get("source")
    if not isinstance(source_descriptor, Mapping):
        raise ReplayError("Manifest source metadata must be an object")

    source_image = _load_verified_rgb_image(
        _manifest_artifact_path(manifest_path, manifest, "source"), "source"
    )
    control_image = _load_verified_rgb_image(
        _manifest_artifact_path(manifest_path, manifest, "control"), "control"
    )
    try:
        original_value = source_descriptor["original_size"]
        prepared_value = source_descriptor["prepared_size"]
        if (
            not isinstance(original_value, list)
            or len(original_value) != 2
            or any(
                isinstance(part, bool) or not isinstance(part, int) or part < 1
                for part in original_value
            )
            or original_value[0] * original_value[1] > MAX_SOURCE_PIXELS
        ):
            raise ValueError("original_size is invalid")
        if (
            not isinstance(prepared_value, list)
            or len(prepared_value) != 2
            or tuple(prepared_value) != source_image.size
            or control_image.size != source_image.size
        ):
            raise ValueError("prepared_size does not match source/control artifacts")
        canny = CannyConfig.from_dict(source_descriptor["canny"])
        diagnostics = PreparationDiagnostics.from_dict(
            source_descriptor["diagnostics"]
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise ReplayError("Manifest source metadata is invalid") from exc

    prepared = PreparedSketch(
        image=source_image,
        control=control_image,
        original_size=(original_value[0], original_value[1]),
        prepared_size=(prepared_value[0], prepared_value[1]),
        source_sha256=image_sha256(source_image),
        control_sha256=image_sha256(control_image),
        canny=canny,
        diagnostics=diagnostics,
    )

    candidate_file_key = selected_entry.get("file")
    if not isinstance(candidate_file_key, str) or not candidate_file_key:
        raise ReplayError("Manifest candidate entry is missing its file reference")
    candidate_image = _load_verified_rgb_image(
        _manifest_artifact_path(manifest_path, manifest, candidate_file_key),
        f"candidate {selected_entry.get('id', '')!r}",
    )

    entry_id = selected_entry.get("id")
    entry_seed = selected_entry.get("seed")
    if not isinstance(entry_id, str) or not entry_id:
        raise ReplayError("Manifest candidate entry has an invalid id")
    if (
        isinstance(entry_seed, bool)
        or not isinstance(entry_seed, int)
        or not 0 <= entry_seed <= _MAX_SEED
    ):
        raise ReplayError("Manifest candidate entry has an invalid seed")

    raw_scores = selected_entry.get("scores", {})
    if not isinstance(raw_scores, Mapping):
        raw_scores = {}
    raw_badges = raw_scores.get("badges", ())
    badges = (
        tuple(str(badge) for badge in raw_badges)
        if isinstance(raw_badges, (list, tuple))
        else ()
    )
    scores = TechnicalScores(
        structure_similarity=float(raw_scores.get("structure_similarity", 0.0)),
        edge_cleanliness=float(raw_scores.get("edge_cleanliness", 0.0)),
        distinctiveness=float(raw_scores.get("distinctiveness", 0.0)),
        badges=badges,
    )
    raw_parent_id = selected_entry.get("parent_id")
    raw_metadata = selected_entry.get("backend_metadata", {})

    return Candidate(
        id=entry_id,
        image=candidate_image,
        seed=entry_seed,
        recipe=resolved_recipe,
        scores=scores,
        prepared=prepared,
        parent_id=str(raw_parent_id) if raw_parent_id is not None else None,
        backend_metadata=dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {},
    )


def _try_load_mlx_backend(
    *,
    preset_name: str,
    preset_manager: PresetManager,
    local_files_only: bool,
) -> Backend:
    try:
        module = importlib.import_module("aisketcher.mlx_backend")
    except ImportError as exc:
        raise OptionalDependencyError(
            "The 'mlx' backend is not available in this installation. "
            "Use 'auto', 'diffusers', or 'fake' instead."
        ) from exc

    backend_cls = getattr(module, "MlxFluxBackend", None)
    model_cfg_cls = getattr(module, "MlxFluxModelConfig", None)
    settings_cls = getattr(module, "MlxFluxSettings", None)
    if callable(backend_cls) and callable(model_cfg_cls) and callable(settings_cls):
        selected_preset = get_preset(preset_name)
        base_model = next(
            (model for model in selected_preset.models if model.role == "base-edit"),
            None,
        )
        if base_model is None:
            fallback_preset = get_preset("mlx-flux2-klein-edit@1")
            base_model = fallback_preset.models[0]
            steps = fallback_preset.steps
            guidance_scale = fallback_preset.guidance_scale
        else:
            steps = selected_preset.steps
            guidance_scale = selected_preset.guidance_scale
        backend = backend_cls(
            model=model_cfg_cls(
                repo_id=base_model.repo_id,
                revision=base_model.revision,
                base_path=preset_manager.model_destination(base_model),
                quantize=4,
            ),
            settings=settings_cls(
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                quantize=4,
            ),
            local_files_only=local_files_only,
        )
        if isinstance(backend, Backend):
            return backend

    raise OptionalDependencyError(
        "The 'mlx' backend module does not provide a compatible Backend implementation."
    )


def list_tool_definitions() -> list[dict[str, Any]]:
    """Return the MCP tool catalog with JSON Schema input definitions."""

    return [
        {
            "name": "aisketcher_list_presets",
            "description": (
                "List AIsketcher curated model presets, installation status, "
                "download sizes, required controls, steps, guidance scale, and pinned models."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "aisketcher_prepare_sketch",
            "description": (
                "Normalize a sketch image, extract a Canny structure control, and "
                "compute content hashes and preparation diagnostics."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Path to the input sketch image file.",
                    },
                    "max_side": {
                        "type": "integer",
                        "minimum": 64,
                        "maximum": MAX_GENERATION_DIMENSION,
                        "default": 1024,
                        "description": "Maximum edge length (divisible by 8).",
                    },
                    "canny_low": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 254,
                        "description": "Optional lower Canny threshold (requires canny_high).",
                    },
                    "canny_high": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 255,
                        "description": "Optional upper Canny threshold (requires canny_low).",
                    },
                },
                "required": ["image_path"],
                "additionalProperties": False,
            },
        },
        {
            "name": "aisketcher_explore_seeds",
            "description": (
                "Prepare a sketch, explore deterministic seeds with a selected preset "
                "and backend, and export a sanitized, SHA-256 verified study manifest."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Path to the input sketch image file.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Creative prompt guiding generation.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Directory where the study artifacts and manifest.json will be exported.",
                    },
                    "preset": {
                        "type": "string",
                        "description": "Curated preset name or alias (defaults to server default_preset).",
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["auto", "fake", "diffusers", "mlx"],
                        "description": "Generation backend to use (defaults to server default_backend).",
                    },
                    "outputs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 4,
                        "description": "Number of candidate outputs to generate (1..8).",
                    },
                    "seed_mode": {
                        "type": "string",
                        "enum": ["scout", "locked", "explicit"],
                        "default": "scout",
                        "description": "Deterministic seed selection mode.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Starting seed for 'scout' mode or fixed seed for 'locked' mode.",
                    },
                    "seeds": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 1,
                        "description": "Explicit seed list when seed_mode is 'explicit'.",
                    },
                    "structure": {
                        "type": "string",
                        "enum": ["loose", "balanced", "faithful"],
                        "default": "balanced",
                        "description": "How closely outputs should follow the sketch structure.",
                    },
                    "profile": {
                        "type": "string",
                        "default": "graphic_design",
                        "description": "Designer intent profile label.",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Optional negative prompt override.",
                    },
                    "steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 150,
                        "description": "Optional denoising step count override.",
                    },
                    "guidance_scale": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 30,
                        "description": "Optional guidance scale override.",
                    },
                    "control_strength": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 2,
                        "description": "Optional structure control strength override.",
                    },
                    "canny_low": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 254,
                        "description": "Optional lower Canny threshold (requires canny_high).",
                    },
                    "canny_high": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 255,
                        "description": "Optional upper Canny threshold (requires canny_low).",
                    },
                    "max_side": {
                        "type": "integer",
                        "minimum": 64,
                        "maximum": MAX_GENERATION_DIMENSION,
                        "default": 1024,
                        "description": "Optional maximum prepared edge length (divisible by 8).",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": False,
                        "description": "Allow replacing an existing canonical AIsketcher export directory.",
                    },
                },
                "required": ["image_path", "prompt", "output_dir"],
                "additionalProperties": False,
            },
        },
        {
            "name": "aisketcher_vary_candidate",
            "description": (
                "Verify a source manifest, select a parent candidate, generate linked "
                "variations with optional structure lock, and export the variation study."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": {
                        "type": "string",
                        "description": "Path to a source manifest.json or export directory.",
                    },
                    "candidate_id": {
                        "type": "string",
                        "description": "Parent candidate ID to vary (mutually exclusive with candidate_index).",
                    },
                    "candidate_index": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Zero-based parent candidate index to vary.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Directory where the variation study and manifest.json will be exported.",
                    },
                    "strength": {
                        "type": "string",
                        "enum": ["subtle", "balanced", "bold"],
                        "default": "subtle",
                        "description": "Variation strength.",
                    },
                    "lock_structure": {
                        "type": "boolean",
                        "default": True,
                        "description": "Keep the parent sketch structure control locked.",
                    },
                    "outputs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 4,
                        "description": "Number of variation outputs to generate (1..8).",
                    },
                    "seed_mode": {
                        "type": "string",
                        "enum": ["scout", "locked", "explicit"],
                        "description": "Deterministic seed selection mode.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Base seed for 'scout' mode or fixed seed for 'locked' mode.",
                    },
                    "seeds": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 1,
                        "description": "Explicit seed list when seed_mode is 'explicit'.",
                    },
                    "backend": {
                        "type": "string",
                        "description": "Generation backend ('auto', 'fake', 'diffusers', 'mlx', or 'flux2-klein').",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": False,
                        "description": "Allow replacing an existing canonical AIsketcher export directory.",
                    },
                },
                "required": ["manifest_path", "output_dir"],
                "additionalProperties": False,
            },
        },
        {
            "name": "aisketcher_inspect_manifest",
            "description": (
                "Load a manifest v1 file, verify all artifact SHA-256 hashes and the "
                "canonical recipe digest, and return structured study metadata."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": {
                        "type": "string",
                        "description": "Path to a manifest.json file or export directory.",
                    },
                },
                "required": ["manifest_path"],
                "additionalProperties": False,
            },
        },
        {
            "name": "aisketcher_replay_manifest",
            "description": (
                "Verify and deterministically replay a manifest v1 study in strict or "
                "compatible mode, optionally exporting the replayed study."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest_path": {
                        "type": "string",
                        "description": "Path to a manifest.json file or export directory.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional export directory for the replayed study.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["strict", "compatible"],
                        "default": "strict",
                        "description": "Replay strictness mode.",
                    },
                    "backend": {
                        "type": "string",
                        "description": "Generation backend ('auto', 'fake', 'diffusers', 'mlx', or 'flux2-klein').",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": False,
                        "description": "Allow replacing an existing canonical export at output_dir.",
                    },
                },
                "required": ["manifest_path"],
                "additionalProperties": False,
            },
        },
    ]


class McpServer:
    """Stateless JSON-RPC 2.0 dispatcher implementing the AIsketcher MCP server."""

    def __init__(self, config: McpServerConfig | None = None) -> None:
        self.config = config or McpServerConfig()
        self._preset_manager = PresetManager(
            cache_dir=self.config.cache_path,
            allow_downloads=self.config.allow_downloads,
        )
        self._initialized = False
        self._tool_handlers: dict[
            str, Callable[[Mapping[str, Any]], dict[str, Any]]
        ] = {
            "aisketcher_list_presets": self._tool_list_presets,
            "aisketcher_prepare_sketch": self._tool_prepare_sketch,
            "aisketcher_explore_seeds": self._tool_explore_seeds,
            "aisketcher_vary_candidate": self._tool_vary_candidate,
            "aisketcher_inspect_manifest": self._tool_inspect_manifest,
            "aisketcher_replay_manifest": self._tool_replay_manifest,
        }

    def _resolve_path(self, raw_path: str, *, field_name: str) -> Path:
        return resolve_workspace_path(
            raw_path,
            workspace_dir=self.config.workspace_path,
            field_name=field_name,
        )

    def _resolve_manifest_path(self, raw_path: str) -> Path:
        resolved = self._resolve_path(raw_path, field_name="manifest_path")
        if resolved.is_dir():
            return self._resolve_path(
                str(resolved / "manifest.json"), field_name="manifest_path"
            )
        return resolved

    def _build_studio(self, *, preset: str, backend: str) -> Studio:
        canonical_preset = get_preset(preset).name
        normalized_backend = backend.strip().lower()
        if normalized_backend not in _RUNTIME_BACKENDS:
            raise ValidationError(
                "backend must be one of: auto, fake, diffusers, mlx, mlx-flux2-klein, flux2-klein"
            )

        if normalized_backend == "fake":
            return Studio(
                FakeBackend(),
                preset=canonical_preset,
                preset_manager=self._preset_manager,
            )

        install_target = (
            "flux2-klein-edit@1"
            if normalized_backend == "flux2-klein"
            else canonical_preset
        )
        if self.config.allow_downloads:
            plan = self._preset_manager.plan_install(install_target)
            if not plan.installed:
                self._preset_manager.install(install_target, confirm=True)

        if normalized_backend == "auto":
            return Studio.from_preset(
                canonical_preset,
                device=self.config.device,
                preset_manager=self._preset_manager,
                local_files_only=True,
            )
        if normalized_backend == "diffusers":
            diffusers_backend = DiffusersBackend(
                device=self.config.device,
                preset_manager=self._preset_manager,
                local_files_only=True,
            )
            return Studio(
                diffusers_backend,
                preset=canonical_preset,
                preset_manager=self._preset_manager,
            )
        if normalized_backend == "flux2-klein":
            if self.config.device == "mlx":
                raise ValidationError(
                    "backend='flux2-klein' does not support device='mlx'; "
                    "use backend='mlx' with preset='mlx-flux2-klein-edit@1'"
                )
            return Studio.from_preset(
                "flux2-klein-edit@1",
                device=self.config.device,
                preset_manager=self._preset_manager,
                local_files_only=True,
            )
        mlx_backend = _try_load_mlx_backend(
            preset_name=canonical_preset,
            preset_manager=self._preset_manager,
            local_files_only=True,
        )
        return Studio(
            mlx_backend,
            preset=canonical_preset,
            preset_manager=self._preset_manager,
        )

    @staticmethod
    def _result_response(
        request_id: str | int | None, result: dict[str, Any]
    ) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error_response(
        request_id: str | int | None, code: int, message: str
    ) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def handle_message(
        self, message: str | Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message and return a response dict or None."""

        parsed: Any
        if isinstance(message, str):
            try:
                parsed = json.loads(message)
            except json.JSONDecodeError as exc:
                return self._error_response(
                    None, JSONRPC_PARSE_ERROR, f"Parse error: {exc.msg}"
                )
        else:
            parsed = message

        if not isinstance(parsed, Mapping):
            return self._error_response(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: JSON-RPC message must be an object",
            )

        has_id = "id" in parsed
        raw_id = parsed.get("id")
        if has_id and (
            isinstance(raw_id, bool)
            or not isinstance(raw_id, (str, int, type(None)))
        ):
            return self._error_response(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string, integer, or null",
            )
        request_id: str | int | None = raw_id if has_id else None

        if parsed.get("jsonrpc") != "2.0":
            return self._error_response(
                request_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'",
            )

        method = parsed.get("method")
        if not isinstance(method, str) or not method:
            return self._error_response(
                request_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'method' must be a non-empty string",
            )

        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            return None

        raw_params = parsed.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            return self._error_response(
                request_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'params' must be an object",
            )

        if method == "initialize":
            requested_version = params.get("protocolVersion")
            negotiated_version = (
                requested_version
                if isinstance(requested_version, str)
                and requested_version in SUPPORTED_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return self._result_response(
                request_id,
                {
                    "protocolVersion": negotiated_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "aisketcher",
                        "version": __version__,
                    },
                },
            )

        if method == "notifications/initialized":
            self._initialized = True
            return self._result_response(request_id, {})

        if method == "ping":
            return self._result_response(request_id, {})

        if method == "tools/list":
            return self._result_response(
                request_id, {"tools": list_tool_definitions()}
            )

        if method == "tools/call":
            return self._handle_tools_call(request_id, params)

        return self._error_response(
            request_id,
            JSONRPC_METHOD_NOT_FOUND,
            f"Method not found: {method}",
        )

    def _handle_tools_call(
        self, request_id: str | int | None, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return self._error_response(
                request_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'name' must be a non-empty string",
            )

        raw_arguments = params.get("arguments")
        if raw_arguments is None:
            arguments: Mapping[str, Any] = {}
        elif isinstance(raw_arguments, Mapping):
            arguments = raw_arguments
        else:
            return self._error_response(
                request_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'arguments' must be an object",
            )

        handler = self._tool_handlers.get(tool_name)
        if handler is None:
            return self._error_response(
                request_id,
                JSONRPC_INVALID_PARAMS,
                f"Unknown tool: {tool_name}",
            )

        try:
            payload = handler(arguments)
        except Exception as exc:
            error_payload = {
                "error": type(exc).__name__,
                "message": str(exc),
            }
            return self._result_response(
                request_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                error_payload,
                                ensure_ascii=False,
                                sort_keys=True,
                                allow_nan=False,
                            ),
                        }
                    ],
                    "structuredContent": error_payload,
                    "isError": True,
                },
            )

        return self._result_response(
            request_id,
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            payload,
                            ensure_ascii=False,
                            sort_keys=True,
                            allow_nan=False,
                        ),
                    }
                ],
                "structuredContent": payload,
                "isError": False,
            },
        )

    def _tool_list_presets(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(args, frozenset())
        presets_payload: list[dict[str, Any]] = []
        for preset_def in PresetManager.available():
            plan = self._preset_manager.plan_install(preset_def.name)
            presets_payload.append(
                {
                    "name": preset_def.name,
                    "label": preset_def.label,
                    "installed": plan.installed,
                    "estimated_bytes": preset_def.estimated_bytes,
                    "download_bytes": plan.download_bytes,
                    "cached_bytes": plan.cached_bytes,
                    "required_control": preset_def.required_control,
                    "width": preset_def.width,
                    "height": preset_def.height,
                    "max_dimension": preset_def.max_dimension,
                    "steps": preset_def.steps,
                    "guidance_scale": preset_def.guidance_scale,
                    "scheduler": preset_def.scheduler,
                    "models": [
                        {
                            "repo_id": item.repo_id,
                            "revision": item.revision,
                            "role": item.role,
                            "installed": item.installed,
                            "estimated_bytes": item.estimated_bytes,
                        }
                        for item in plan.items
                    ],
                }
            )
        return {
            "default_preset": self.config.default_preset,
            "default_backend": self.config.default_backend,
            "allow_downloads": self.config.allow_downloads,
            "presets": presets_payload,
        }

    def _tool_prepare_sketch(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(
            args, frozenset({"image_path", "max_side", "canny_low", "canny_high"})
        )
        image_path = self._resolve_path(
            _require_str(args, "image_path"), field_name="image_path"
        )
        if not image_path.is_file():
            raise ValidationError(f"image_path does not exist: {image_path}")
        max_side = _optional_int(
            args,
            "max_side",
            default=1024,
            minimum=64,
            maximum=MAX_GENERATION_DIMENSION,
        )
        assert max_side is not None
        canny_low = _optional_int(args, "canny_low", minimum=0, maximum=254)
        canny_high = _optional_int(args, "canny_high", minimum=1, maximum=255)
        canny = _build_canny_config(canny_low, canny_high)

        prepared = prepare(image_path, max_side=max_side, canny=canny)
        return {
            "original_size": list(prepared.original_size),
            "prepared_size": list(prepared.prepared_size),
            "source_sha256": prepared.source_sha256,
            "control_sha256": prepared.control_sha256,
            "canny": prepared.canny.to_dict(),
            "diagnostics": prepared.diagnostics.to_dict(),
        }

    def _tool_explore_seeds(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(
            args,
            frozenset(
                {
                    "image_path",
                    "prompt",
                    "output_dir",
                    "preset",
                    "backend",
                    "outputs",
                    "seed_mode",
                    "seed",
                    "seeds",
                    "structure",
                    "profile",
                    "negative_prompt",
                    "steps",
                    "guidance_scale",
                    "control_strength",
                    "canny_low",
                    "canny_high",
                    "max_side",
                    "overwrite",
                }
            ),
        )
        image_path = self._resolve_path(
            _require_str(args, "image_path"), field_name="image_path"
        )
        if not image_path.is_file():
            raise ValidationError(f"image_path does not exist: {image_path}")
        prompt = _require_str(args, "prompt")
        output_dir = self._resolve_path(
            _require_str(args, "output_dir"), field_name="output_dir"
        )

        preset_name = (
            _optional_str(args, "preset", default=self.config.default_preset)
            or self.config.default_preset
        )
        backend_name = (
            _optional_str(args, "backend", default=self.config.default_backend)
            or self.config.default_backend
        )
        if backend_name.strip().lower() not in _CONFIG_BACKENDS:
            raise ValidationError(
                "backend must be one of: auto, fake, diffusers, mlx"
            )

        seed_mode = _optional_str(args, "seed_mode", default="scout") or "scout"
        seed = _optional_int(args, "seed", minimum=0, maximum=_MAX_SEED)
        seeds = _optional_int_list(args, "seeds")

        explicit_outputs = _optional_int(args, "outputs", minimum=1, maximum=8)
        if explicit_outputs is not None:
            outputs = explicit_outputs
        elif seed_mode == SeedMode.EXPLICIT.value and seeds is not None:
            outputs = len(seeds)
        else:
            outputs = 4

        structure_text = (
            _optional_str(args, "structure", default=StructureMode.BALANCED.value)
            or StructureMode.BALANCED.value
        )
        profile = (
            _optional_str(args, "profile", default="graphic_design")
            or "graphic_design"
        )
        negative_prompt = _optional_str(args, "negative_prompt", allow_empty=True)
        steps = _optional_int(args, "steps", minimum=1, maximum=150)
        guidance_scale = _optional_float(
            args, "guidance_scale", minimum=0.0, maximum=30.0
        )
        control_strength = _optional_float(
            args, "control_strength", minimum=0.0, maximum=2.0
        )
        canny_low = _optional_int(args, "canny_low", minimum=0, maximum=254)
        canny_high = _optional_int(args, "canny_high", minimum=1, maximum=255)
        max_side = _optional_int(
            args,
            "max_side",
            default=1024,
            minimum=64,
            maximum=MAX_GENERATION_DIMENSION,
        )
        assert max_side is not None
        overwrite = _optional_bool(args, "overwrite", default=False)

        canny = _build_canny_config(canny_low, canny_high)
        seed_plan = _build_seed_plan(
            seed_mode=seed_mode,
            seed=seed,
            seeds=seeds,
            outputs=outputs,
        )
        recipe_override = (
            Recipe(
                steps=steps,
                guidance_scale=guidance_scale,
                control_strength=control_strength,
                negative_prompt=negative_prompt,
            )
            if any(
                item is not None
                for item in (steps, guidance_scale, control_strength, negative_prompt)
            )
            else None
        )

        studio = self._build_studio(preset=preset_name, backend=backend_name)
        prepared = studio.prepare(image_path, max_side=max_side, canny=canny)
        intent = Intent(prompt=prompt, profile=profile, structure=structure_text)
        study = studio.explore(
            prepared,
            intent=intent,
            outputs=outputs,
            seed_plan=seed_plan,
            recipe=recipe_override,
        )
        manifest_path = study.export(output_dir, overwrite=overwrite)
        _, exported_manifest = load_manifest(manifest_path)

        return {
            "study_id": study.id,
            "manifest_path": str(manifest_path),
            "recipe_sha256": exported_manifest["recipe_sha256"],
            "preset": study.recipe.preset,
            "backend": study.backend,
            "seed_plan": exported_manifest["seed_plan"],
            "candidates": [
                {
                    "id": candidate.id,
                    "seed": candidate.seed,
                    "path": str(
                        manifest_path.parent
                        / Path(
                            exported_manifest["files"][f"candidate:{candidate.id}"][
                                "path"
                            ]
                        )
                    ),
                    "scores": candidate.scores.to_dict(),
                }
                for candidate in study.candidates
            ],
            "contact_sheet_path": str(
                manifest_path.parent
                / Path(exported_manifest["files"]["contact_sheet"]["path"])
            ),
        }

    def _tool_vary_candidate(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(
            args,
            frozenset(
                {
                    "manifest_path",
                    "candidate_id",
                    "candidate_index",
                    "output_dir",
                    "strength",
                    "lock_structure",
                    "outputs",
                    "seed_mode",
                    "seed",
                    "seeds",
                    "backend",
                    "overwrite",
                }
            ),
        )
        resolved_manifest_path = self._resolve_manifest_path(
            _require_str(args, "manifest_path")
        )
        output_dir = self._resolve_path(
            _require_str(args, "output_dir"), field_name="output_dir"
        )

        candidate_id = _optional_str(args, "candidate_id")
        candidate_index = _optional_int(args, "candidate_index", minimum=0)
        strength = (
            _optional_str(args, "strength", default=VariationStrength.SUBTLE.value)
            or VariationStrength.SUBTLE.value
        )
        lock_structure = _optional_bool(args, "lock_structure", default=True)
        seed_mode = _optional_str(args, "seed_mode")
        seed = _optional_int(args, "seed", minimum=0, maximum=_MAX_SEED)
        seeds = _optional_int_list(args, "seeds")
        backend_name = (
            _optional_str(args, "backend", default=self.config.default_backend)
            or self.config.default_backend
        )
        overwrite = _optional_bool(args, "overwrite", default=False)

        explicit_outputs = _optional_int(args, "outputs", minimum=1, maximum=8)
        if explicit_outputs is not None:
            outputs = explicit_outputs
        elif seed_mode == SeedMode.EXPLICIT.value and seeds is not None:
            outputs = len(seeds)
        else:
            outputs = 4

        manifest_path, manifest = load_manifest(resolved_manifest_path)
        verify_manifest_files(manifest_path, manifest)
        parent_candidate = _reconstruct_candidate_from_manifest(
            manifest_path,
            manifest,
            candidate_id=candidate_id,
            candidate_index=candidate_index,
        )

        seed_plan: SeedPlan | None
        if seed_mode is None and seed is None and seeds is None:
            seed_plan = None
        else:
            effective_seed_mode = seed_mode or SeedMode.SCOUT.value
            seed_plan = _build_seed_plan(
                seed_mode=effective_seed_mode,
                seed=seed,
                seeds=seeds,
                outputs=outputs,
                default_base_seed=(parent_candidate.seed + 1) % (1 << 63),
            )

        studio = self._build_studio(
            preset=parent_candidate.recipe.preset,
            backend=backend_name,
        )
        locks: tuple[str, ...] = ("structure",) if lock_structure else ()
        variants = studio.vary(
            parent_candidate,
            outputs=outputs,
            strength=strength,
            locks=locks,
            seed_plan=seed_plan,
        )
        exported_manifest_path = variants.export(output_dir, overwrite=overwrite)
        _, exported_manifest = load_manifest(exported_manifest_path)

        return {
            "study_id": variants.id,
            "parent_id": parent_candidate.id,
            "manifest_path": str(exported_manifest_path),
            "recipe_sha256": exported_manifest["recipe_sha256"],
            "preset": variants.recipe.preset,
            "backend": variants.backend,
            "seed_plan": exported_manifest["seed_plan"],
            "lineage": exported_manifest["lineage"],
            "candidates": [
                {
                    "id": candidate.id,
                    "seed": candidate.seed,
                    "parent_id": candidate.parent_id,
                    "path": str(
                        exported_manifest_path.parent
                        / Path(
                            exported_manifest["files"][f"candidate:{candidate.id}"][
                                "path"
                            ]
                        )
                    ),
                    "scores": candidate.scores.to_dict(),
                }
                for candidate in variants.candidates
            ],
            "contact_sheet_path": str(
                exported_manifest_path.parent
                / Path(exported_manifest["files"]["contact_sheet"]["path"])
            ),
        }

    def _tool_inspect_manifest(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(args, frozenset({"manifest_path"}))
        resolved_manifest_path = self._resolve_manifest_path(
            _require_str(args, "manifest_path")
        )
        manifest_path, manifest = load_manifest(resolved_manifest_path)
        verified_files = verify_manifest_files(manifest_path, manifest)

        recipe_value = manifest.get("recipe")
        if not isinstance(recipe_value, Mapping):
            raise ReplayError("Manifest recipe must be an object")
        expected_recipe_hash = manifest.get("recipe_sha256")
        actual_recipe_hash = canonical_sha256(recipe_value)
        recipe_hash_valid = (
            isinstance(expected_recipe_hash, str)
            and expected_recipe_hash == actual_recipe_hash
        )

        files_map = manifest.get("files", {})
        raw_candidates = manifest.get("candidates", [])
        inspected_candidates: list[dict[str, Any]] = []
        if isinstance(raw_candidates, list):
            for entry in raw_candidates:
                if not isinstance(entry, Mapping):
                    continue
                file_key = entry.get("file")
                rel_path: str | None = None
                if isinstance(file_key, str) and isinstance(files_map, Mapping):
                    descriptor = files_map.get(file_key)
                    if isinstance(descriptor, Mapping) and isinstance(
                        descriptor.get("path"), str
                    ):
                        rel_path = descriptor["path"]
                inspected_candidates.append(
                    {
                        "id": entry.get("id"),
                        "seed": entry.get("seed"),
                        "parent_id": entry.get("parent_id"),
                        "file": file_key,
                        "path": (
                            str(manifest_path.parent / Path(rel_path))
                            if rel_path is not None
                            else None
                        ),
                        "scores": entry.get("scores"),
                        "backend_metadata": entry.get("backend_metadata"),
                    }
                )

        return {
            "valid": recipe_hash_valid,
            "manifest_path": str(manifest_path),
            "run_id": manifest.get("run_id"),
            "schema": manifest.get("schema"),
            "kind": manifest.get("kind"),
            "backend": manifest.get("backend"),
            "preset": recipe_value.get("preset"),
            "recipe_sha256": expected_recipe_hash,
            "computed_recipe_sha256": actual_recipe_hash,
            "recipe_hash_valid": recipe_hash_valid,
            "verified_files": list(verified_files),
            "seed_plan": manifest.get("seed_plan"),
            "selection": manifest.get("selection"),
            "lineage": manifest.get("lineage"),
            "candidates": inspected_candidates,
        }

    def _tool_replay_manifest(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_arguments(
            args,
            frozenset({"manifest_path", "output_dir", "mode", "backend", "overwrite"}),
        )
        resolved_manifest_path = self._resolve_manifest_path(
            _require_str(args, "manifest_path")
        )
        raw_output_dir = _optional_str(args, "output_dir")
        output_dir = (
            self._resolve_path(raw_output_dir, field_name="output_dir")
            if raw_output_dir is not None
            else None
        )
        mode_text = (
            _optional_str(args, "mode", default=ReplayMode.STRICT.value)
            or ReplayMode.STRICT.value
        )
        backend_name = (
            _optional_str(args, "backend", default=self.config.default_backend)
            or self.config.default_backend
        )
        overwrite = _optional_bool(args, "overwrite", default=False)

        manifest_path, manifest = load_manifest(resolved_manifest_path)
        preset_name = self.config.default_preset
        recipe_value = manifest.get("recipe")
        if isinstance(recipe_value, Mapping) and isinstance(
            recipe_value.get("preset"), str
        ):
            try:
                preset_name = get_preset(recipe_value["preset"]).name
            except ValidationError:
                preset_name = self.config.default_preset

        studio = self._build_studio(preset=preset_name, backend=backend_name)
        report = studio.replay(manifest_path, mode=mode_text)
        if report.study is None:
            raise ReplayError("Replay did not produce a study")

        exported_manifest_path: Path | None = None
        exported_manifest: dict[str, Any] | None = None
        if output_dir is not None:
            exported_manifest_path = report.study.export(
                output_dir, overwrite=overwrite
            )
            _, exported_manifest = load_manifest(exported_manifest_path)

        candidates_payload: list[dict[str, Any]] = []
        for index, candidate in enumerate(report.study.candidates):
            entry: dict[str, Any] = {
                "id": candidate.id,
                "seed": candidate.seed,
                "parent_id": candidate.parent_id,
                "scores": candidate.scores.to_dict(),
                "hash_matches_original": (
                    report.candidate_hash_matches[index]
                    if index < len(report.candidate_hash_matches)
                    else None
                ),
            }
            if exported_manifest_path is not None and exported_manifest is not None:
                rel_path = exported_manifest["files"][f"candidate:{candidate.id}"][
                    "path"
                ]
                entry["path"] = str(exported_manifest_path.parent / Path(rel_path))
            candidates_payload.append(entry)

        return {
            "study_id": report.study.id,
            "mode": report.mode.value,
            "backend": report.study.backend,
            "preset": report.study.recipe.preset,
            "verified_files": list(report.verified_files),
            "drift": list(report.drift),
            "warnings": list(report.warnings),
            "exact_candidate_match": report.exact_candidate_match,
            "recipe_sha256": canonical_sha256(report.study.recipe.to_dict()),
            "candidates": candidates_payload,
            "exported_manifest_path": (
                str(exported_manifest_path)
                if exported_manifest_path is not None
                else None
            ),
        }


def run_stdio_server(
    config: McpServerConfig | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server over stdio."""

    server = McpServer(config)
    input_stream = sys.stdin if stdin is None else stdin
    output_stream = sys.stdout if stdout is None else stdout
    isolate_stdout = stdout is None

    try:
        while True:
            raw_line = input_stream.readline()
            if raw_line == "":
                break
            if not raw_line.strip():
                continue
            if isolate_stdout:
                with redirect_stdout(sys.stderr):
                    response = server.handle_message(raw_line)
            else:
                response = server.handle_message(raw_line)
            if response is None:
                continue
            output_stream.write(
                json.dumps(response, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            output_stream.flush()
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aisketcher-mcp",
        description="Run the AIsketcher MCP stdio JSON-RPC 2.0 server.",
    )
    parser.add_argument(
        "--preset",
        default="dreamshaper-canny@1",
        help="Default curated preset (default: dreamshaper-canny@1).",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "fake", "diffusers", "mlx"),
        help="Default generation backend (default: auto).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "mlx", "cpu"),
        help="Execution device for local backends (default: auto).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional local model cache directory.",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=None,
        help="Optional workspace root directory restricting all file paths.",
    )
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Permit downloading curated pinned models when missing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m aisketcher.mcp_server``."""

    args = _parser().parse_args(argv)
    try:
        config = McpServerConfig(
            default_preset=args.preset,
            default_backend=args.backend,
            cache_dir=args.cache_dir,
            workspace_dir=args.workspace_dir,
            allow_downloads=args.allow_downloads,
            device=args.device,
        )
        return run_stdio_server(config)
    except (AIsketcherError, OSError, ValueError) as exc:
        print(f"aisketcher mcp: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "JSONRPC_INTERNAL_ERROR",
    "JSONRPC_INVALID_PARAMS",
    "JSONRPC_INVALID_REQUEST",
    "JSONRPC_METHOD_NOT_FOUND",
    "JSONRPC_PARSE_ERROR",
    "MCP_PROTOCOL_VERSION",
    "McpServer",
    "McpServerConfig",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "list_tool_definitions",
    "main",
    "resolve_workspace_path",
    "run_stdio_server",
]


if __name__ == "__main__":
    raise SystemExit(main())
