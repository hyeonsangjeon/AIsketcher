"""Dependency-lazy Apple Silicon MLX backend for FLUX.2 [klein] 4B image editing.

This module deliberately performs no ``mlx`` or ``mflux`` import at module load
time so AIsketcher can be imported and tested on Linux, Windows, and CI hosts
without Apple Silicon dependencies installed.

FLUX.2 [klein] is a unified generation/editing pipeline rather than a
ControlNet. AIsketcher's normalized source image is written to an isolated
temporary PNG and passed as the reference image unless an explicit
``GenerationRequest.init_image`` is present.
"""

from __future__ import annotations

import gc
import importlib
import math
import os
import platform
import re
import sys
import tempfile
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

from .errors import (
    GenerationError,
    ModelUnavailableError,
    OptionalDependencyError,
    ValidationError,
)
from .models import (
    BackendCapabilities,
    GenerationRequest,
    GenerationResult,
    VariationStrength,
)

DEFAULT_MLX_FLUX2_KLEIN_REPO_ID = "black-forest-labs/FLUX.2-klein-4B"
"""Official Apache-2.0 FLUX.2 [klein] 4B repository."""

_VALID_QUANTIZE_BITS = (None, 4, 8)
_MFLUX_SCHEDULER = "flow_match_euler_discrete"


def _validate_quantize(value: int | None, label: str) -> int | None:
    if isinstance(value, bool) or (
        value is not None and not isinstance(value, int)
    ) or value not in _VALID_QUANTIZE_BITS:
        raise ValidationError(f"{label} must be None, 4, or 8")
    return value


@dataclass(frozen=True, slots=True)
class MlxFluxModelConfig:
    """Model location and quantization config for the Apple Silicon MLX backend.

    ``revision`` deliberately has no default. The Hub's moving ``main`` branch
    is not reproducible, so a real load is rejected until the registry supplies
    an immutable commit hash.
    """

    repo_id: str = DEFAULT_MLX_FLUX2_KLEIN_REPO_ID
    revision: str | None = None
    base_path: Path | None = None
    quantize: int | None = 8
    license_id: str = "apache-2.0"

    def __post_init__(self) -> None:
        repo_id = self.repo_id.strip()
        if not repo_id or len(repo_id) > 300:
            raise ValidationError("MlxFluxModelConfig.repo_id must be 1..300 characters")
        revision = self.revision
        if revision is not None:
            revision = revision.strip()
            if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise ValidationError(
                    "MlxFluxModelConfig.revision must be an immutable 40-character "
                    "Hub commit hash or null"
                )
            revision = revision.lower()
        quantize = _validate_quantize(self.quantize, "MlxFluxModelConfig.quantize")
        license_id = self.license_id.strip()
        if not license_id or len(license_id) > 100:
            raise ValidationError("MlxFluxModelConfig.license_id must be 1..100 characters")
        object.__setattr__(self, "repo_id", repo_id)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "quantize", quantize)
        object.__setattr__(self, "license_id", license_id)
        if self.base_path is not None:
            raw_path = os.fspath(self.base_path)
            if not str(raw_path).strip():
                raise ValidationError("MlxFluxModelConfig.base_path cannot be empty")
            object.__setattr__(self, "base_path", Path(self.base_path).expanduser())


@dataclass(frozen=True, slots=True)
class MlxFluxSettings:
    """Runtime-safe defaults for the distilled 4B checkpoint on Apple Silicon."""

    num_inference_steps: int = 4
    guidance_scale: float = 1.0
    quantize: int | None = 8
    cleanup_between_outputs: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_inference_steps, bool)
            or not isinstance(self.num_inference_steps, int)
            or not 1 <= self.num_inference_steps <= 50
        ):
            raise ValidationError("num_inference_steps must be between 1 and 50")
        if (
            isinstance(self.guidance_scale, bool)
            or not isinstance(self.guidance_scale, (int, float))
            or not math.isfinite(float(self.guidance_scale))
            or not 0 <= float(self.guidance_scale) <= 30
        ):
            raise ValidationError("guidance_scale must be finite and between 0 and 30")
        _validate_quantize(self.quantize, "MlxFluxSettings.quantize")
        if not isinstance(self.cleanup_between_outputs, bool):
            raise ValidationError("cleanup_between_outputs must be a bool")


@dataclass(frozen=True, slots=True)
class MlxProgress:
    """Small, UI-neutral progress event emitted by the MLX backend."""

    phase: Literal["loading", "generating", "complete", "cancelled"]
    output_index: int
    output_count: int
    seed: int | None
    step: int
    total_steps: int


class MlxGenerationCancelled(GenerationError):
    """Raised when a caller-provided cancellation hook stops MLX generation."""


@dataclass(slots=True)
class _MlxRuntime:
    mx: Any
    edit_cls: Any
    model_config_cls: Any
    snapshot_download: Callable[..., str] | None = None


class _CancelSignal(Exception):
    """Internal control-flow exception raised from an mflux step callback."""

    def __init__(self, step: int = 0) -> None:
        super().__init__("cancelled")
        self.step = step


class _MlxStepCallback:
    """Bridges mflux per-step callbacks to AIsketcher progress and cancellation."""

    def __init__(
        self,
        backend: MlxFluxBackend,
        *,
        output_index: int,
        output_count: int,
        seed: int,
    ) -> None:
        self._backend = backend
        self._output_index = output_index
        self._output_count = output_count
        self._seed = seed

    def call_in_loop(
        self,
        t: int,
        seed: int,
        prompt: str,
        latents: Any,
        config: Any,
        time_steps: Any,
    ) -> None:
        del seed, prompt, latents, config, time_steps
        completed_steps = int(t) + 1
        self._backend._report(
            MlxProgress(
                phase="generating",
                output_index=self._output_index,
                output_count=self._output_count,
                seed=self._seed,
                step=completed_steps,
                total_steps=self._backend.settings.num_inference_steps,
            )
        )
        if self._backend._cancel_requested():
            raise _CancelSignal(completed_steps)


_VARIATION_PROMPT_METHOD = "deterministic-edit-prompt-v1"
_DENOISE_PROMPT_METHOD = "mapped-to-edit-prompt-v1"

_VARIATION_EDIT_INSTRUCTIONS: dict[VariationStrength, str] = {
    VariationStrength.SUBTLE: (
        "Apply a subtle edit. Keep the result very close to the reference image; "
        "make only restrained changes to styling, color, material, lighting, and "
        "fine details."
    ),
    VariationStrength.BALANCED: (
        "Apply a balanced edit. Keep the reference clearly recognizable while "
        "allowing noticeable changes to styling, color, material, lighting, and "
        "secondary details."
    ),
    VariationStrength.BOLD: (
        "Apply a bold edit. Make substantial changes to styling, color, material, "
        "lighting, and secondary forms while keeping the result recognizably "
        "derived from the reference image."
    ),
}

_STRUCTURE_LOCK_INSTRUCTION = (
    "Structure lock is active: preserve the reference composition, camera framing, "
    "subject placement, silhouettes, proportions, and major geometry."
)
_STRUCTURE_UNLOCKED_INSTRUCTION = (
    "Structure lock is not active: composition and major geometry may evolve when "
    "the requested edit benefits from it."
)


@dataclass(frozen=True, slots=True)
class _VariationPromptPlan:
    prompt: str
    requested: VariationStrength
    applied: VariationStrength
    structure_locked: bool


class MlxFluxBackend:
    """Native Apple Silicon MLX adapter for FLUX.2 [klein] 4B via ``mflux``.

    ``mlx`` and ``mflux`` are imported only when real model loading is needed.
    Outputs are generated sequentially so unified memory stays bounded across
    multi-seed scouts and each seed preserves deterministic replay semantics.
    """

    name = "mlx-flux2-klein"

    def __init__(
        self,
        *,
        model: MlxFluxModelConfig | None = None,
        settings: MlxFluxSettings | None = None,
        local_files_only: bool = True,
        pipeline: Any | None = None,
        runtime: _MlxRuntime | None = None,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[MlxProgress], None] | None = None,
    ) -> None:
        if (
            model is not None
            and settings is not None
            and model.quantize != settings.quantize
        ):
            raise ValidationError(
                "MlxFluxModelConfig.quantize and MlxFluxSettings.quantize must match "
                f"({model.quantize!r} != {settings.quantize!r})"
            )
        resolved_model = (
            model
            if model is not None
            else MlxFluxModelConfig(
                quantize=settings.quantize if settings is not None else 8
            )
        )
        resolved_settings = (
            settings
            if settings is not None
            else MlxFluxSettings(quantize=resolved_model.quantize)
        )
        self.model = resolved_model
        self.settings = resolved_settings
        self.local_files_only = local_files_only
        self._pipeline = pipeline
        self._pipeline_was_injected = pipeline is not None
        self._owns_pipeline = pipeline is None
        self._runtime = runtime
        self._should_cancel = should_cancel
        self._on_progress = on_progress
        self._cancel_event = threading.Event()

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            controls=("reference-image",),
            supports_seed=True,
            supports_negative_prompt=False,
            supports_variation=True,
            schedulers=("flow-match-euler",),
            max_outputs=8,
        )

    @staticmethod
    def _check_platform() -> None:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ModelUnavailableError(
                "Apple Silicon MLX backend requires macOS on arm64 (Apple Silicon)"
            )

    def _import_runtime(self) -> _MlxRuntime:
        if self._runtime is not None:
            return self._runtime
        self._check_platform()
        try:
            mx = importlib.import_module("mlx.core")
            flux2_variants = importlib.import_module("mflux.models.flux2.variants")
            mflux_config = importlib.import_module("mflux.models.common.config")
            edit_cls = flux2_variants.Flux2KleinEdit
            model_config_cls = mflux_config.ModelConfig
        except (ImportError, AttributeError) as exc:
            if sys.version_info < (3, 11):
                raise OptionalDependencyError(
                    "Apple Silicon MLX generation requires Python 3.11+ and: "
                    "pip install 'aisketcher[mlx]'"
                ) from exc
            raise OptionalDependencyError(
                "Apple Silicon MLX generation requires: pip install 'aisketcher[mlx]'"
            ) from exc
        snapshot_download: Callable[..., str] | None = None
        with suppress(ImportError, AttributeError):
            hub = importlib.import_module("huggingface_hub")
            candidate = getattr(hub, "snapshot_download", None)
            if callable(candidate):
                snapshot_download = candidate
        self._runtime = _MlxRuntime(
            mx=mx,
            edit_cls=edit_cls,
            model_config_cls=model_config_cls,
            snapshot_download=snapshot_download,
        )
        return self._runtime

    def _report(self, event: MlxProgress) -> None:
        if self._on_progress is None:
            return
        try:
            self._on_progress(event)
        except Exception as exc:
            raise GenerationError(f"MLX FLUX.2 progress callback failed: {exc}") from exc

    def _cancel_requested(self) -> bool:
        if self._cancel_event.is_set():
            return True
        if self._should_cancel is None:
            return False
        try:
            return bool(self._should_cancel())
        except Exception as exc:
            raise GenerationError(
                f"MLX FLUX.2 cancellation callback failed: {exc}"
            ) from exc

    def request_cancel(self) -> None:
        """Cooperatively stop the active or next queued generation call."""

        self._cancel_event.set()

    def cancel(self) -> None:
        """Alias used by providers that expose a generic cancellation method."""

        self.request_cancel()

    def _raise_if_cancelled(
        self,
        *,
        output_index: int,
        output_count: int,
        seed: int | None,
        step: int = 0,
    ) -> None:
        if not self._cancel_requested():
            return
        self._report(
            MlxProgress(
                phase="cancelled",
                output_index=output_index,
                output_count=output_count,
                seed=seed,
                step=step,
                total_steps=self.settings.num_inference_steps,
            )
        )
        raise MlxGenerationCancelled("MLX FLUX.2 generation was cancelled")

    def _resolve_model_path(self, runtime: _MlxRuntime) -> str:
        if self.model.base_path is not None:
            resolved = Path(os.path.abspath(os.fspath(self.model.base_path)))
            if not resolved.is_dir():
                raise ModelUnavailableError(
                    f"Managed MLX model directory does not exist: {resolved}"
                )
            return str(resolved)
        if runtime.snapshot_download is None:
            raise ModelUnavailableError(
                "huggingface_hub.snapshot_download is required to load pinned MLX "
                "weights without a managed base_path"
            )
        return str(
            runtime.snapshot_download(
                repo_id=self.model.repo_id,
                revision=self.model.revision,
                local_files_only=self.local_files_only,
            )
        )

    def _load_pipeline(self, runtime: _MlxRuntime, *, output_count: int) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if self.model.revision is None:
            raise ModelUnavailableError(
                "MLX FLUX.2 Klein has no immutable revision configured. "
                "Pass the pinned revision selected by AIsketcher's model registry."
            )
        self._report(
            MlxProgress(
                phase="loading",
                output_index=0,
                output_count=output_count,
                seed=None,
                step=0,
                total_steps=self.settings.num_inference_steps,
            )
        )
        try:
            model_path = self._resolve_model_path(runtime)
            model_config = runtime.model_config_cls.flux2_klein_4b()
            pipeline = runtime.edit_cls(
                quantize=self.settings.quantize,
                model_path=model_path,
                model_config=model_config,
                small_decoder=False,
            )
        except (GenerationError, ModelUnavailableError, OptionalDependencyError):
            raise
        except Exception as exc:
            location = (
                "the managed local model directory"
                if self.model.base_path is not None
                else ("local cache" if self.local_files_only else "Hugging Face Hub")
            )
            raise ModelUnavailableError(
                f"Could not load pinned FLUX.2 Klein MLX weights from {location}: {exc}"
            ) from exc
        self._pipeline = pipeline
        return pipeline

    @staticmethod
    def _variation_strength_from_denoise(
        denoise_strength: float,
    ) -> VariationStrength:
        """Map the public 0..1 edit amount to AIsketcher's three UX levels.

        FLUX.2 Klein's unified edit pipeline uses reference token conditioning
        rather than latent-noise img2img blending. Boundaries are the midpoints
        between Studio's canonical 0.25, 0.45, and 0.65 values.
        """

        if (
            isinstance(denoise_strength, bool)
            or not isinstance(denoise_strength, (int, float))
            or not math.isfinite(float(denoise_strength))
            or not 0 <= float(denoise_strength) <= 1
        ):
            raise ValidationError("MLX FLUX.2 denoise_strength must be between 0 and 1")
        value = float(denoise_strength)
        if value <= 0.35:
            return VariationStrength.SUBTLE
        if value <= 0.55:
            return VariationStrength.BALANCED
        return VariationStrength.BOLD

    @classmethod
    def _variation_prompt_plan(
        cls,
        request: GenerationRequest,
    ) -> _VariationPromptPlan | None:
        """Build the explicit edit directive used in place of denoise strength."""

        if request.denoise_strength is None:
            return None
        mapped_strength = cls._variation_strength_from_denoise(
            request.denoise_strength
        )
        requested_strength = request.recipe.variation_strength or mapped_strength
        if requested_strength != mapped_strength:
            raise ValidationError(
                "The resolved variation strength does not match denoise_strength "
                f"({requested_strength.value} != {mapped_strength.value})"
            )
        structure_locked = "structure" in request.recipe.locks
        structure_instruction = (
            _STRUCTURE_LOCK_INSTRUCTION
            if structure_locked
            else _STRUCTURE_UNLOCKED_INSTRUCTION
        )
        edit_instruction = _VARIATION_EDIT_INSTRUCTIONS[mapped_strength]
        prompt = (
            f"{request.recipe.generation_prompt}\n\n"
            f"AIsketcher edit directive ({mapped_strength.value}): "
            f"{edit_instruction} {structure_instruction}"
        )
        return _VariationPromptPlan(
            prompt=prompt,
            requested=requested_strength,
            applied=mapped_strength,
            structure_locked=structure_locked,
        )

    @staticmethod
    def _reference_image(request: GenerationRequest) -> tuple[Image.Image, str]:
        source = (
            request.init_image
            if request.init_image is not None
            else request.prepared.image
        )
        source_kind = (
            "explicit-init" if request.init_image is not None else "prepared-source"
        )
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize(
            (request.recipe.width, request.recipe.height),
            Image.Resampling.LANCZOS,
        )
        return image, source_kind

    @staticmethod
    def _validate_output_image(
        image: Image.Image, *, expected_size: tuple[int, int], seed: int
    ) -> Image.Image:
        rgb_image = image.convert("RGB")
        if rgb_image.size != expected_size:
            raise GenerationError(
                f"MLX FLUX.2 returned {rgb_image.size[0]}x{rgb_image.size[1]} for seed {seed}; "
                f"expected {expected_size[0]}x{expected_size[1]}"
            )
        pixels = np.asarray(rgb_image, dtype=np.uint8)
        if pixels.size == 0 or (int(pixels.max()) <= 1 and float(pixels.std()) < 0.5):
            raise GenerationError(
                f"MLX FLUX.2 returned a collapsed near-black image for seed {seed}"
            )
        return rgb_image

    @staticmethod
    def _reset_peak_memory(runtime: _MlxRuntime | None) -> None:
        if runtime is None:
            return
        reset_fn = getattr(runtime.mx, "reset_peak_memory", None)
        if callable(reset_fn):
            with suppress(AttributeError, RuntimeError, TypeError):
                reset_fn()

    @staticmethod
    def _peak_memory_mb(runtime: _MlxRuntime | None) -> float | None:
        if runtime is None:
            return None
        get_peak_fn = getattr(runtime.mx, "get_peak_memory", None)
        if not callable(get_peak_fn):
            return None
        try:
            raw_bytes = get_peak_fn()
        except (AttributeError, RuntimeError, TypeError):
            return None
        if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, (int, float)):
            return None
        value = float(raw_bytes)
        if not math.isfinite(value) or value < 0:
            return None
        return round(value / (1024 * 1024), 2)

    @staticmethod
    def _cleanup_mlx(runtime: _MlxRuntime | None) -> None:
        gc.collect()
        if runtime is None:
            return
        clear_fn = getattr(runtime.mx, "clear_cache", None)
        if callable(clear_fn):
            with suppress(AttributeError, RuntimeError, TypeError):
                clear_fn()

    @staticmethod
    def _safe_generation_time(output: Any) -> float | None:
        raw = getattr(output, "generation_time", None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            return None
        return round(value, 3)

    def _generate_one(
        self,
        *,
        request: GenerationRequest,
        pipeline: Any,
        runtime: _MlxRuntime | None,
        seed: int,
        output_index: int,
        output_count: int,
        ref_path: Path,
        generation_prompt: str,
    ) -> tuple[Image.Image, float | None, float | None]:
        self._raise_if_cancelled(
            output_index=output_index,
            output_count=output_count,
            seed=seed,
            step=0,
        )
        self._reset_peak_memory(runtime)

        callbacks = getattr(pipeline, "callbacks", None)
        in_loop_list = getattr(callbacks, "in_loop", None)
        step_callback: _MlxStepCallback | None = None
        if isinstance(in_loop_list, list):
            step_callback = _MlxStepCallback(
                self,
                output_index=output_index,
                output_count=output_count,
                seed=seed,
            )
            in_loop_list.append(step_callback)
        else:
            self._report(
                MlxProgress(
                    phase="generating",
                    output_index=output_index,
                    output_count=output_count,
                    seed=seed,
                    step=0,
                    total_steps=self.settings.num_inference_steps,
                )
            )

        output: Any | None = None
        try:
            output = pipeline.generate_image(
                seed=seed,
                prompt=generation_prompt,
                num_inference_steps=self.settings.num_inference_steps,
                height=request.recipe.height,
                width=request.recipe.width,
                guidance=float(self.settings.guidance_scale),
                image_paths=[str(ref_path)],
                image_strength=None,
                scheduler=_MFLUX_SCHEDULER,
            )
            self._raise_if_cancelled(
                output_index=output_index,
                output_count=output_count,
                seed=seed,
                step=self.settings.num_inference_steps,
            )
            raw_image = getattr(output, "image", None)
            if raw_image is None:
                raise GenerationError(f"MLX FLUX.2 returned no image for seed {seed}")
            if not isinstance(raw_image, Image.Image):
                raise GenerationError(
                    f"MLX FLUX.2 did not return a PIL image for seed {seed}"
                )
            expected_size = (request.recipe.width, request.recipe.height)
            image = self._validate_output_image(
                raw_image, expected_size=expected_size, seed=seed
            )
            peak_memory_mb = self._peak_memory_mb(runtime)
            generation_time_s = self._safe_generation_time(output)
            return image, peak_memory_mb, generation_time_s
        except _CancelSignal as exc:
            self._report(
                MlxProgress(
                    phase="cancelled",
                    output_index=output_index,
                    output_count=output_count,
                    seed=seed,
                    step=exc.step,
                    total_steps=self.settings.num_inference_steps,
                )
            )
            raise MlxGenerationCancelled("MLX FLUX.2 generation was cancelled") from exc
        except GenerationError:
            raise
        except Exception as exc:
            if type(exc).__name__ == "StopImageGenerationException":
                self._report(
                    MlxProgress(
                        phase="cancelled",
                        output_index=output_index,
                        output_count=output_count,
                        seed=seed,
                        step=0,
                        total_steps=self.settings.num_inference_steps,
                    )
                )
                raise MlxGenerationCancelled(
                    "MLX FLUX.2 generation was cancelled"
                ) from exc
            raise
        finally:
            if step_callback is not None and isinstance(in_loop_list, list):
                with suppress(ValueError):
                    in_loop_list.remove(step_callback)
            output = None

    def _validate_request(self, request: GenerationRequest) -> None:
        if request.recipe.steps != self.settings.num_inference_steps:
            raise ValidationError(
                "The resolved MLX FLUX.2 recipe steps do not match the backend settings "
                f"({request.recipe.steps} != {self.settings.num_inference_steps})"
            )
        if not math.isclose(
            request.recipe.guidance_scale,
            float(self.settings.guidance_scale),
            rel_tol=0,
            abs_tol=1e-9,
        ):
            raise ValidationError(
                "The resolved MLX FLUX.2 recipe guidance scale does not match the "
                f"backend settings ({request.recipe.guidance_scale:g} != "
                f"{float(self.settings.guidance_scale):g})"
            )
        if request.recipe.negative_prompt:
            raise ValidationError(
                "MLX FLUX.2 Klein does not support a string negative prompt"
            )
        if request.recipe.scheduler not in self.capabilities.schedulers:
            raise ValidationError(
                f"MLX FLUX.2 Klein does not support scheduler {request.recipe.scheduler!r}"
            )

    def _generate(self, request: GenerationRequest) -> list[GenerationResult]:
        self._validate_request(request)
        output_count = len(request.seeds)
        if not 1 <= output_count <= self.capabilities.max_outputs:
            raise ValidationError(
                f"MLX FLUX.2 requires 1..{self.capabilities.max_outputs} seeds"
            )
        max_seed = (1 << 63) - 1
        if any(
            isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= max_seed
            for seed in request.seeds
        ):
            raise ValidationError("MLX FLUX.2 seeds must be non-negative 63-bit integers")

        variation_plan = self._variation_prompt_plan(request)
        runtime: _MlxRuntime | None = self._runtime
        if self._pipeline is None:
            self._raise_if_cancelled(
                output_index=0,
                output_count=output_count,
                seed=None,
            )
            runtime = self._import_runtime()
            pipeline = self._load_pipeline(runtime, output_count=output_count)
        else:
            pipeline = self._pipeline

        reference, source_kind = self._reference_image(request)
        generation_prompt = (
            variation_plan.prompt
            if variation_plan is not None
            else request.recipe.generation_prompt
        )
        base_source = (
            "injected"
            if self._pipeline_was_injected
            else (
                "managed-local-dir"
                if self.model.base_path is not None
                else "pinned"
            )
        )
        results: list[GenerationResult] = []

        with tempfile.TemporaryDirectory(prefix="aisketcher-mlx-ref-") as temp_dir:
            ref_path = Path(temp_dir) / "reference.png"
            reference.save(ref_path, format="PNG")

            for output_index, seed in enumerate(request.seeds, start=1):
                image, peak_memory_mb, generation_time_s = self._generate_one(
                    request=request,
                    pipeline=pipeline,
                    runtime=runtime,
                    seed=seed,
                    output_index=output_index,
                    output_count=output_count,
                    ref_path=ref_path,
                    generation_prompt=generation_prompt,
                )
                results.append(
                    GenerationResult(
                        image=image,
                        seed=seed,
                        metadata={
                            "backend": self.name,
                            "model_repo_id": self.model.repo_id,
                            "model_revision": self.model.revision,
                            "model_license": self.model.license_id,
                            "base_source": base_source,
                            "device": "mlx",
                            "quantize": self.settings.quantize,
                            "num_inference_steps": self.settings.num_inference_steps,
                            "guidance_scale": float(self.settings.guidance_scale),
                            "sequential": True,
                            "reference_source": source_kind,
                            "denoise_strength_requested": request.denoise_strength,
                            "denoise_strength_applied": None,
                            "denoise_strength_method": (
                                _DENOISE_PROMPT_METHOD
                                if variation_plan is not None
                                else None
                            ),
                            "variation_strength_requested": (
                                variation_plan.requested.value
                                if variation_plan is not None
                                else None
                            ),
                            "variation_strength_applied": (
                                variation_plan.applied.value
                                if variation_plan is not None
                                else None
                            ),
                            "variation_strength_method": (
                                _VARIATION_PROMPT_METHOD
                                if variation_plan is not None
                                else None
                            ),
                            "structure_lock_applied_to_prompt": (
                                variation_plan.structure_locked
                                if variation_plan is not None
                                else False
                            ),
                            "mlx_peak_memory_mb": peak_memory_mb,
                            "generation_time_s": generation_time_s,
                        },
                    )
                )
                self._report(
                    MlxProgress(
                        phase="complete",
                        output_index=output_index,
                        output_count=output_count,
                        seed=seed,
                        step=self.settings.num_inference_steps,
                        total_steps=self.settings.num_inference_steps,
                    )
                )
                if self.settings.cleanup_between_outputs:
                    self._cleanup_mlx(runtime)
        return results

    def generate(self, request: GenerationRequest) -> list[GenerationResult]:
        try:
            return self._generate(request)
        finally:
            self._cancel_event.clear()

    def close(self) -> None:
        """Release owned MLX model references and reclaim unified memory cache."""

        self.request_cancel()
        self._pipeline = None
        self._cleanup_mlx(self._runtime)

    def __enter__(self) -> MlxFluxBackend:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_MLX_FLUX2_KLEIN_REPO_ID",
    "MlxFluxBackend",
    "MlxFluxModelConfig",
    "MlxFluxSettings",
    "MlxGenerationCancelled",
    "MlxProgress",
]
