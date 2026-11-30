from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image

from aisketcher import Backend, FakeBackend, Intent, SeedPlan, Studio
from aisketcher.errors import (
    GenerationError,
    ModelUnavailableError,
    OptionalDependencyError,
    ValidationError,
)
from aisketcher.mlx_backend import (
    DEFAULT_MLX_FLUX2_KLEIN_REPO_ID,
    MlxFluxBackend,
    MlxFluxModelConfig,
    MlxFluxSettings,
    MlxGenerationCancelled,
    MlxProgress,
    _MlxRuntime,
)
from aisketcher.models import GenerationRequest, VariationStrength
from aisketcher.presets import resolve_recipe

HERITAGE_SEED_63BIT = 6_764_547_109_648_557_242


class FakeMlxCore:
    def __init__(self, peak_bytes: int = 3 * 1024 * 1024 * 1024) -> None:
        self.peak_bytes = peak_bytes
        self.reset_peak_calls = 0
        self.get_peak_calls = 0
        self.clear_cache_calls = 0

    def reset_peak_memory(self) -> None:
        self.reset_peak_calls += 1

    def get_peak_memory(self) -> int:
        self.get_peak_calls += 1
        return self.peak_bytes

    def clear_cache(self) -> None:
        self.clear_cache_calls += 1


class FakeModelConfig:
    flux2_klein_4b_calls: ClassVar[int] = 0

    @classmethod
    def flux2_klein_4b(cls) -> SimpleNamespace:
        cls.flux2_klein_4b_calls += 1
        return SimpleNamespace(model_name=DEFAULT_MLX_FLUX2_KLEIN_REPO_ID)


class FakeCallbackRegistry:
    def __init__(self) -> None:
        self.in_loop: list[Any] = []


class FakeMfluxEditModel:
    init_calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(
        self,
        *,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: Any | None = None,
        small_decoder: bool = False,
        output_image: Any | None = None,
        use_callbacks: bool = False,
        generation_time: float = 1.25,
    ) -> None:
        self.quantize = quantize
        self.model_path = model_path
        self.model_config = model_config
        self.small_decoder = small_decoder
        self._output_image = output_image
        self._generation_time = generation_time
        self.calls: list[dict[str, Any]] = []
        self.observed_ref_paths: list[Path] = []
        self.observed_ref_modes: list[str] = []
        self.observed_ref_sizes: list[tuple[int, int]] = []
        self.observed_ref_pixels: list[tuple[int, int, int]] = []
        if use_callbacks:
            self.callbacks: FakeCallbackRegistry | None = FakeCallbackRegistry()
        self.__class__.init_calls.append(
            {
                "quantize": quantize,
                "model_path": model_path,
                "model_config": model_config,
                "small_decoder": small_decoder,
            }
        )

    def generate_image(
        self,
        *,
        seed: int,
        prompt: str,
        num_inference_steps: int = 4,
        height: int = 1024,
        width: int = 1024,
        guidance: float = 1.0,
        image_paths: list[str] | None = None,
        image_strength: float | None = None,
        scheduler: str = "flow_match_euler_discrete",
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "seed": seed,
                "prompt": prompt,
                "num_inference_steps": num_inference_steps,
                "height": height,
                "width": width,
                "guidance": guidance,
                "image_paths": list(image_paths) if image_paths is not None else None,
                "image_strength": image_strength,
                "scheduler": scheduler,
            }
        )
        ref_bytes = b""
        if image_paths:
            ref_path = Path(image_paths[0])
            assert ref_path.is_file(), "Temporary reference PNG must exist during generation"
            self.observed_ref_paths.append(ref_path)
            ref_bytes = ref_path.read_bytes()
            with Image.open(ref_path) as ref_img:
                self.observed_ref_modes.append(ref_img.mode)
                self.observed_ref_sizes.append(ref_img.size)
                pixel = ref_img.convert("RGB").getpixel((0, 0))
                assert isinstance(pixel, tuple)
                self.observed_ref_pixels.append((int(pixel[0]), int(pixel[1]), int(pixel[2])))

        callbacks = getattr(self, "callbacks", None)
        if callbacks is not None:
            for step in range(num_inference_steps):
                for subscriber in list(callbacks.in_loop):
                    subscriber.call_in_loop(
                        t=step,
                        seed=seed,
                        prompt=prompt,
                        latents=None,
                        config=None,
                        time_steps=None,
                    )

        if self._output_image is not None:
            image = self._output_image
        else:
            digest = hashlib.sha256(
                f"{seed}|{prompt}|{width}x{height}".encode() + ref_bytes
            ).digest()
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = 40 + (digest[0] % 180)
            arr[:, :, 1] = 40 + (digest[1] % 180)
            arr[:, :, 2] = 40 + (digest[2] % 180)
            arr[: height // 2, : width // 2, 0] = 200
            image = Image.fromarray(arr, mode="RGB")

        return SimpleNamespace(image=image, generation_time=self._generation_time)


class FailingMfluxEditModel:
    def __init__(self, **_kwargs: Any) -> None:
        raise RuntimeError("synthetic mflux model load failure")


def make_runtime(
    *,
    mx: FakeMlxCore | None = None,
    edit_cls: Any = FakeMfluxEditModel,
    snapshot_download: Any = None,
) -> tuple[_MlxRuntime, FakeMlxCore]:
    fake_mx = mx or FakeMlxCore()
    return (
        _MlxRuntime(
            mx=fake_mx,
            edit_cls=edit_cls,
            model_config_cls=FakeModelConfig,
            snapshot_download=snapshot_download,
        ),
        fake_mx,
    )


def make_request(
    *,
    seeds: tuple[int, ...] = (11, 22),
    init_image: Image.Image | None = None,
    denoise_strength: float | None = None,
    variation_strength: VariationStrength | None = None,
    locks: tuple[str, ...] = (),
) -> GenerationRequest:
    studio = Studio(FakeBackend())
    prepared = studio.prepare(Image.new("RGB", (96, 64), "white"), max_side=96)
    recipe = resolve_recipe(
        "flux2-klein-edit@1",
        Intent("Turn this sketch into a paper-cut fantasy castle"),
        None,
        backend_name="mlx-flux2-klein",
        capabilities=MlxFluxBackend().capabilities,
    )
    recipe = replace(
        recipe,
        width=96,
        height=64,
        variation_strength=variation_strength,
        locks=locks,
    )
    resolved_denoise = (
        denoise_strength
        if denoise_strength is not None
        else (0.25 if init_image is not None else None)
    )
    return GenerationRequest(
        prepared=prepared,
        recipe=recipe,
        seeds=seeds,
        init_image=init_image,
        denoise_strength=resolved_denoise,
    )


def test_lazy_import_does_not_load_mlx_or_mflux() -> None:
    script = (
        "import sys; "
        "import aisketcher.mlx_backend as mod; "
        "backend = mod.MlxFluxBackend(); "
        "assert backend.name == 'mlx-flux2-klein'; "
        "assert 'mlx' not in sys.modules; "
        "assert 'mlx.core' not in sys.modules; "
        "assert 'mflux' not in sys.modules; "
        "print('OK')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "OK"


def test_backend_protocol_and_capabilities() -> None:
    backend = MlxFluxBackend()
    assert isinstance(backend, Backend)
    assert backend.name == "mlx-flux2-klein"
    assert backend.capabilities.controls == ("reference-image",)
    assert backend.capabilities.supports_seed is True
    assert backend.capabilities.supports_negative_prompt is False
    assert backend.capabilities.supports_variation is True
    assert backend.capabilities.schedulers == ("flow-match-euler",)
    assert backend.capabilities.max_outputs == 8


@pytest.mark.parametrize("quantize", [None, 4, 8])
def test_model_config_and_settings_accept_valid_quantize(quantize: int | None) -> None:
    cfg = MlxFluxModelConfig(revision="A" * 40, quantize=quantize)
    settings = MlxFluxSettings(quantize=quantize)
    assert cfg.revision == "a" * 40
    assert cfg.quantize == quantize
    assert settings.quantize == quantize


@pytest.mark.parametrize("bad_quantize", [2, 6, 16, True, False])
def test_model_config_and_settings_reject_invalid_quantize(bad_quantize: Any) -> None:
    with pytest.raises(ValidationError, match="quantize"):
        MlxFluxModelConfig(quantize=bad_quantize)
    with pytest.raises(ValidationError, match="quantize"):
        MlxFluxSettings(quantize=bad_quantize)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repo_id": "   "},
        {"revision": "main"},
        {"revision": "abc123"},
        {"license_id": ""},
    ],
)
def test_model_config_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MlxFluxModelConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_inference_steps": 0},
        {"num_inference_steps": 51},
        {"num_inference_steps": True},
        {"guidance_scale": -0.1},
        {"guidance_scale": 31.0},
        {"guidance_scale": float("nan")},
        {"guidance_scale": True},
        {"cleanup_between_outputs": "yes"},
    ],
)
def test_settings_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MlxFluxSettings(**kwargs)


def test_platform_guard_rejects_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    backend = MlxFluxBackend(model=MlxFluxModelConfig(revision="a" * 40))

    with pytest.raises(
        ModelUnavailableError,
        match=r"Apple Silicon MLX backend requires macOS on arm64 \(Apple Silicon\)",
    ):
        backend.generate(make_request(seeds=(7,)))


def test_platform_guard_rejects_intel_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    backend = MlxFluxBackend(model=MlxFluxModelConfig(revision="a" * 40))

    with pytest.raises(ModelUnavailableError, match="Apple Silicon"):
        backend.generate(make_request(seeds=(7,)))


def test_injected_pipeline_bypasses_platform_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)

    results = backend.generate(make_request(seeds=(7,)))

    assert len(results) == 1
    assert results[0].seed == 7
    assert results[0].metadata["device"] == "mlx"
    assert results[0].metadata["mlx_peak_memory_mb"] is None


@pytest.mark.parametrize("missing_module", ["mlx.core", "mflux.models.flux2.variants"])
def test_missing_optional_dependency_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
    missing_module: str,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    def fake_import(name: str) -> Any:
        if name == missing_module:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return SimpleNamespace(
            Flux2KleinEdit=FakeMfluxEditModel,
            ModelConfig=FakeModelConfig,
        )

    monkeypatch.setattr("aisketcher.mlx_backend.importlib.import_module", fake_import)
    backend = MlxFluxBackend(model=MlxFluxModelConfig(revision="a" * 40))

    expected_pattern = (
        r"Apple Silicon MLX generation requires Python 3\.11\+ and: pip install 'aisketcher\[mlx\]'"
        if sys.version_info < (3, 11)
        else r"Apple Silicon MLX generation requires: pip install 'aisketcher\[mlx\]'"
    )
    with pytest.raises(
        OptionalDependencyError,
        match=expected_pattern,
    ):
        backend.generate(make_request(seeds=(7,)))


def test_import_runtime_loads_expected_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    fake_mx = FakeMlxCore()
    fake_snapshot = lambda **_kwargs: "/fake/snapshot"  # noqa: E731
    modules: dict[str, Any] = {
        "mlx.core": fake_mx,
        "mflux.models.flux2.variants": SimpleNamespace(Flux2KleinEdit=FakeMfluxEditModel),
        "mflux.models.common.config": SimpleNamespace(ModelConfig=FakeModelConfig),
        "huggingface_hub": SimpleNamespace(snapshot_download=fake_snapshot),
    }
    monkeypatch.setattr(
        "aisketcher.mlx_backend.importlib.import_module",
        lambda name: modules[name],
    )

    imported = MlxFluxBackend()._import_runtime()

    assert imported.mx is fake_mx
    assert imported.edit_cls is FakeMfluxEditModel
    assert imported.model_config_cls is FakeModelConfig
    assert imported.snapshot_download is fake_snapshot


def test_real_loader_requires_immutable_revision() -> None:
    FakeMfluxEditModel.init_calls.clear()
    runtime, _ = make_runtime()
    backend = MlxFluxBackend(runtime=runtime)

    with pytest.raises(ModelUnavailableError, match="immutable revision"):
        backend.generate(make_request(seeds=(7,)))

    assert FakeMfluxEditModel.init_calls == []


def test_managed_local_model_dir_loaded_without_leaking_paths(tmp_path: Path) -> None:
    FakeMfluxEditModel.init_calls.clear()
    runtime, fake_mx = make_runtime()
    model_dir = tmp_path / "flux2-klein-4b"
    model_dir.mkdir()
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(
            revision="a" * 40,
            base_path=model_dir,
            quantize=4,
        ),
        local_files_only=True,
        runtime=runtime,
    )

    result = backend.generate(make_request(seeds=(7,)))[0]

    assert len(FakeMfluxEditModel.init_calls) == 1
    init_kwargs = FakeMfluxEditModel.init_calls[0]
    assert init_kwargs["quantize"] == 4
    assert init_kwargs["model_path"] == str(model_dir)
    assert init_kwargs["small_decoder"] is False
    assert init_kwargs["model_config"].model_name == DEFAULT_MLX_FLUX2_KLEIN_REPO_ID
    assert result.metadata["backend"] == "mlx-flux2-klein"
    assert result.metadata["device"] == "mlx"
    assert result.metadata["quantize"] == 4
    assert result.metadata["sequential"] is True
    assert result.metadata["base_source"] == "managed-local-dir"
    assert result.metadata["mlx_peak_memory_mb"] == 3072.0
    assert str(tmp_path) not in str(result.metadata)
    assert fake_mx.reset_peak_calls == 1
    assert fake_mx.get_peak_calls == 1
    assert fake_mx.clear_cache_calls == 1


def test_missing_base_path_fails_closed_before_mflux_load(tmp_path: Path) -> None:
    runtime, _ = make_runtime()
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(
            revision="a" * 40,
            base_path=tmp_path / "does-not-exist",
            quantize=4,
        ),
        runtime=runtime,
    )
    with pytest.raises(ModelUnavailableError, match="does not exist"):
        backend.generate(make_request(seeds=(7,)))


def test_mismatched_model_and_settings_quantize_rejected() -> None:
    with pytest.raises(ValidationError, match="quantize must match"):
        MlxFluxBackend(
            model=MlxFluxModelConfig(revision="a" * 40, quantize=4),
            settings=MlxFluxSettings(quantize=8),
        )


def test_hub_loader_uses_pinned_snapshot_download(tmp_path: Path) -> None:
    FakeMfluxEditModel.init_calls.clear()
    snapshot_calls: list[dict[str, Any]] = []
    snapshot_dir = tmp_path / "hub-snapshot"

    def fake_snapshot_download(**kwargs: Any) -> str:
        snapshot_calls.append(kwargs)
        return str(snapshot_dir)

    runtime, _ = make_runtime(snapshot_download=fake_snapshot_download)
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(revision="b" * 40),
        settings=MlxFluxSettings(quantize=8),
        local_files_only=True,
        runtime=runtime,
    )

    result = backend.generate(make_request(seeds=(9,)))[0]

    assert snapshot_calls == [
        {
            "repo_id": DEFAULT_MLX_FLUX2_KLEIN_REPO_ID,
            "revision": "b" * 40,
            "local_files_only": True,
        }
    ]
    assert FakeMfluxEditModel.init_calls[0]["model_path"] == str(snapshot_dir)
    assert FakeMfluxEditModel.init_calls[0]["quantize"] == 8
    assert result.metadata["base_source"] == "pinned"
    assert str(tmp_path) not in str(result.metadata)


def test_loader_failure_raises_model_unavailable_error(tmp_path: Path) -> None:
    runtime, _ = make_runtime(edit_cls=FailingMfluxEditModel)
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(revision="a" * 40, base_path=tmp_path),
        runtime=runtime,
    )

    with pytest.raises(ModelUnavailableError, match="Could not load pinned FLUX.2 Klein MLX"):
        backend.generate(make_request(seeds=(7,)))


def test_loader_fails_closed_without_base_path_or_snapshot_download() -> None:
    runtime, _ = make_runtime(snapshot_download=None)
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(revision="a" * 40),
        runtime=runtime,
    )

    with pytest.raises(ModelUnavailableError, match="snapshot_download is required"):
        backend.generate(make_request(seeds=(7,)))


def test_injected_single_seed_and_temp_reference_cleanup() -> None:
    fake_model = FakeMfluxEditModel()
    runtime, fake_mx = make_runtime()
    events: list[MlxProgress] = []
    backend = MlxFluxBackend(
        settings=MlxFluxSettings(quantize=4),
        pipeline=fake_model,
        runtime=runtime,
        on_progress=events.append,
    )
    req = make_request(seeds=(42,))

    results = backend.generate(req)

    assert len(results) == 1
    result = results[0]
    assert result.seed == 42
    assert result.image.size == (96, 64)
    assert result.image.mode == "RGB"
    assert len(fake_model.calls) == 1
    call = fake_model.calls[0]
    assert call["seed"] == 42
    assert call["prompt"] == req.recipe.generation_prompt
    assert call["num_inference_steps"] == 4
    assert call["height"] == 64
    assert call["width"] == 96
    assert call["guidance"] == 1.0
    assert call["image_strength"] is None
    assert call["scheduler"] == "flow_match_euler_discrete"
    assert len(fake_model.observed_ref_paths) == 1
    ref_path = fake_model.observed_ref_paths[0]
    assert not ref_path.exists(), "Temporary reference PNG must be cleaned up immediately"
    assert not ref_path.parent.exists(), "Temporary directory must be cleaned up immediately"
    assert fake_model.observed_ref_modes == ["RGB"]
    assert fake_model.observed_ref_sizes == [(96, 64)]
    assert result.metadata["backend"] == "mlx-flux2-klein"
    assert result.metadata["device"] == "mlx"
    assert result.metadata["sequential"] is True
    assert result.metadata["quantize"] == 4
    assert result.metadata["mlx_peak_memory_mb"] == 3072.0
    assert result.metadata["generation_time_s"] == 1.25
    assert result.metadata["reference_source"] == "prepared-source"
    assert str(ref_path) not in str(result.metadata)
    assert [event.phase for event in events] == ["generating", "complete"]
    assert fake_mx.clear_cache_calls == 1


def test_four_seed_scout_supports_63bit_heritage_seed() -> None:
    fake_model = FakeMfluxEditModel()
    runtime, fake_mx = make_runtime()
    events: list[MlxProgress] = []
    seeds = (HERITAGE_SEED_63BIT, 101, 202, 303)
    backend = MlxFluxBackend(
        pipeline=fake_model,
        runtime=runtime,
        on_progress=events.append,
    )

    results = backend.generate(make_request(seeds=seeds))

    assert tuple(result.seed for result in results) == seeds
    assert [call["seed"] for call in fake_model.calls] == list(seeds)
    assert all(result.metadata["sequential"] is True for result in results)
    assert [event.phase for event in events].count("complete") == 4
    assert fake_mx.reset_peak_calls == 4
    assert fake_mx.get_peak_calls == 4
    assert fake_mx.clear_cache_calls == 4
    assert all(not path.exists() for path in fake_model.observed_ref_paths)


def test_explicit_init_image_is_normalized_and_not_mutated() -> None:
    fake_model = FakeMfluxEditModel()
    init_image = Image.new("RGBA", (32, 48), (10, 20, 30, 128))
    backend = MlxFluxBackend(pipeline=fake_model)

    result = backend.generate(make_request(seeds=(7,), init_image=init_image))[0]

    assert init_image.mode == "RGBA"
    assert init_image.size == (32, 48)
    assert fake_model.observed_ref_modes == ["RGB"]
    assert fake_model.observed_ref_sizes == [(96, 64)]
    assert fake_model.observed_ref_pixels == [(10, 20, 30)]
    assert result.metadata["reference_source"] == "explicit-init"
    assert result.metadata["variation_strength_applied"] == "subtle"
    assert result.metadata["structure_lock_applied_to_prompt"] is False
    assert fake_model.calls[0]["image_strength"] is None
    assert "AIsketcher edit directive (subtle)" in fake_model.calls[0]["prompt"]
    assert "Structure lock is not active" in fake_model.calls[0]["prompt"]


@pytest.mark.parametrize(
    ("denoise_strength", "variation_strength", "instruction_fragment"),
    [
        (0.25, VariationStrength.SUBTLE, "Apply a subtle edit."),
        (0.45, VariationStrength.BALANCED, "Apply a balanced edit."),
        (0.65, VariationStrength.BOLD, "Apply a bold edit."),
    ],
)
@pytest.mark.parametrize("locks", [("structure",), ()])
def test_variation_strength_and_structure_lock_directives(
    denoise_strength: float,
    variation_strength: VariationStrength,
    instruction_fragment: str,
    locks: tuple[str, ...],
) -> None:
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)
    req = make_request(
        seeds=(7,),
        init_image=Image.new("RGB", (96, 64), "navy"),
        denoise_strength=denoise_strength,
        variation_strength=variation_strength,
        locks=locks,
    )

    result = backend.generate(req)[0]

    prompt = fake_model.calls[0]["prompt"]
    assert prompt.startswith(f"{req.recipe.generation_prompt}\n\n")
    assert f"AIsketcher edit directive ({variation_strength.value})" in prompt
    assert instruction_fragment in prompt
    if "structure" in locks:
        assert "Structure lock is active" in prompt
        assert result.metadata["structure_lock_applied_to_prompt"] is True
    else:
        assert "Structure lock is not active" in prompt
        assert result.metadata["structure_lock_applied_to_prompt"] is False
    assert fake_model.calls[0]["image_strength"] is None
    assert result.metadata["denoise_strength_requested"] == denoise_strength
    assert result.metadata["denoise_strength_applied"] is None
    assert result.metadata["denoise_strength_method"] == "mapped-to-edit-prompt-v1"
    assert result.metadata["variation_strength_requested"] == variation_strength.value
    assert result.metadata["variation_strength_applied"] == variation_strength.value
    assert result.metadata["variation_strength_method"] == "deterministic-edit-prompt-v1"


@pytest.mark.parametrize(
    ("denoise_strength", "expected"),
    [
        (0.0, VariationStrength.SUBTLE),
        (0.35, VariationStrength.SUBTLE),
        (0.350001, VariationStrength.BALANCED),
        (0.55, VariationStrength.BALANCED),
        (0.550001, VariationStrength.BOLD),
        (1.0, VariationStrength.BOLD),
    ],
)
def test_variation_strength_boundaries(
    denoise_strength: float, expected: VariationStrength
) -> None:
    assert MlxFluxBackend._variation_strength_from_denoise(denoise_strength) is expected


@pytest.mark.parametrize("bad_denoise", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_denoise_strength_is_rejected(bad_denoise: float) -> None:
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)
    req = make_request(
        seeds=(7,),
        init_image=Image.new("RGB", (96, 64), "navy"),
        denoise_strength=bad_denoise,
    )

    with pytest.raises(ValidationError, match="denoise_strength"):
        backend.generate(req)

    assert fake_model.calls == []


def test_mismatched_variation_strength_and_denoise_is_rejected() -> None:
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)
    req = make_request(
        seeds=(7,),
        init_image=Image.new("RGB", (96, 64), "navy"),
        denoise_strength=0.25,
        variation_strength=VariationStrength.BOLD,
    )

    with pytest.raises(ValidationError, match="does not match"):
        backend.generate(req)

    assert fake_model.calls == []


def test_generation_uses_model_prompt_preserving_original_prompt() -> None:
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)
    base_req = make_request(seeds=(7,))
    translated_req = replace(
        base_req,
        recipe=replace(
            base_req.recipe,
            prompt="귀여운 종이 왕국",
            model_prompt="A cute paper kingdom.",
            prompt_metadata={"status": "translated", "detected_language": "ko"},
        ),
    )

    backend.generate(translated_req)

    assert translated_req.recipe.prompt == "귀여운 종이 왕국"
    assert fake_model.calls[0]["prompt"] == "A cute paper kingdom."


def test_cancellation_before_generation_is_consumed() -> None:
    fake_model = FakeMfluxEditModel()
    events: list[MlxProgress] = []
    backend = MlxFluxBackend(pipeline=fake_model, on_progress=events.append)
    backend.request_cancel()

    with pytest.raises(MlxGenerationCancelled, match="cancelled"):
        backend.generate(make_request(seeds=(7,)))

    assert fake_model.calls == []
    assert events[-1].phase == "cancelled"

    # Cancellation flag is cleared so subsequent requests succeed cleanly.
    results = backend.generate(make_request(seeds=(8,)))
    assert [result.seed for result in results] == [8]


def test_cancellation_before_model_load_skips_loader() -> None:
    FakeMfluxEditModel.init_calls.clear()
    runtime, _ = make_runtime()
    events: list[MlxProgress] = []
    backend = MlxFluxBackend(
        model=MlxFluxModelConfig(revision="a" * 40),
        runtime=runtime,
        on_progress=events.append,
    )
    backend.cancel()

    with pytest.raises(MlxGenerationCancelled, match="cancelled"):
        backend.generate(make_request(seeds=(7,)))

    assert FakeMfluxEditModel.init_calls == []
    assert events[-1].phase == "cancelled"


def test_cancellation_mid_batch_stops_remaining_seeds_and_cleans_temp_dir() -> None:
    fake_model = FakeMfluxEditModel()
    polls = 0
    events: list[MlxProgress] = []

    def should_cancel() -> bool:
        nonlocal polls
        polls += 1
        # Poll 1 is before seed 1 (allow), poll 2 is after seed 1 (cancel).
        return polls >= 2

    backend = MlxFluxBackend(
        pipeline=fake_model,
        should_cancel=should_cancel,
        on_progress=events.append,
    )

    with pytest.raises(MlxGenerationCancelled, match="cancelled"):
        backend.generate(make_request(seeds=(11, 22, 33, 44)))

    assert [call["seed"] for call in fake_model.calls] == [11]
    assert events[-1].phase == "cancelled"
    assert len(fake_model.observed_ref_paths) == 1
    assert not fake_model.observed_ref_paths[0].exists()


def test_cancellation_inside_in_loop_step_callback() -> None:
    fake_model = FakeMfluxEditModel(use_callbacks=True)
    polls = 0
    events: list[MlxProgress] = []

    def should_cancel() -> bool:
        nonlocal polls
        polls += 1
        return polls >= 3

    backend = MlxFluxBackend(
        pipeline=fake_model,
        should_cancel=should_cancel,
        on_progress=events.append,
    )

    with pytest.raises(MlxGenerationCancelled, match="cancelled"):
        backend.generate(make_request(seeds=(7,)))

    assert fake_model.callbacks is not None
    assert fake_model.callbacks.in_loop == []
    assert events[-1].phase == "cancelled"
    assert events[-1].step == 2


def test_wrong_output_size_is_rejected_and_cleans_temp_dir() -> None:
    wrong_size = Image.new("RGB", (64, 64), (120, 80, 40))
    fake_model = FakeMfluxEditModel(output_image=wrong_size)
    backend = MlxFluxBackend(pipeline=fake_model)

    with pytest.raises(GenerationError, match="returned 64x64.*expected 96x64"):
        backend.generate(make_request(seeds=(7,)))

    assert not fake_model.observed_ref_paths[0].exists()


@pytest.mark.parametrize("color", [(0, 0, 0), (1, 1, 1)])
def test_collapsed_near_black_output_is_rejected(
    color: tuple[int, int, int],
) -> None:
    black_image = Image.new("RGB", (96, 64), color)
    fake_model = FakeMfluxEditModel(output_image=black_image)
    backend = MlxFluxBackend(pipeline=fake_model)

    with pytest.raises(GenerationError, match="collapsed near-black image"):
        backend.generate(make_request(seeds=(7,)))

    assert not fake_model.observed_ref_paths[0].exists()


@pytest.mark.parametrize("bad_image", [None, "not-a-pil-image"])
def test_missing_or_non_pil_output_is_rejected(bad_image: Any) -> None:
    class BadOutputModel:
        def generate_image(self, **_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(image=bad_image, generation_time=0.5)

    backend = MlxFluxBackend(pipeline=BadOutputModel())

    with pytest.raises(GenerationError, match="PIL image|no image"):
        backend.generate(make_request(seeds=(7,)))


def test_request_validation_rejects_mismatched_settings_and_bad_seeds() -> None:
    fake_model = FakeMfluxEditModel()
    backend = MlxFluxBackend(pipeline=fake_model)
    base = make_request(seeds=(7,))

    with pytest.raises(ValidationError, match="steps"):
        backend.generate(replace(base, recipe=replace(base.recipe, steps=8)))
    with pytest.raises(ValidationError, match="guidance scale"):
        backend.generate(replace(base, recipe=replace(base.recipe, guidance_scale=2.5)))
    with pytest.raises(ValidationError, match="negative prompt"):
        backend.generate(replace(base, recipe=replace(base.recipe, negative_prompt="blur")))
    with pytest.raises(ValidationError, match="scheduler"):
        backend.generate(replace(base, recipe=replace(base.recipe, scheduler="unipc")))
    with pytest.raises(ValidationError, match="1..8 seeds"):
        backend.generate(replace(base, seeds=()))
    with pytest.raises(ValidationError, match="63-bit"):
        backend.generate(replace(base, seeds=(-1,)))
    with pytest.raises(ValidationError, match="63-bit"):
        backend.generate(replace(base, seeds=(1 << 63,)))

    assert fake_model.calls == []


def test_close_releases_model_and_clears_mlx_cache(tmp_path: Path) -> None:
    runtime, fake_mx = make_runtime()
    with MlxFluxBackend(
        model=MlxFluxModelConfig(revision="a" * 40, base_path=tmp_path),
        runtime=runtime,
    ) as backend:
        backend.generate(make_request(seeds=(7,)))
        assert backend._pipeline is not None
        prev_clears = fake_mx.clear_cache_calls

    assert backend._pipeline is None
    assert fake_mx.clear_cache_calls == prev_clears + 1


def test_studio_explore_export_and_strict_replay_roundtrip(tmp_path: Path) -> None:
    fake_model = FakeMfluxEditModel()
    runtime, _ = make_runtime()
    backend = MlxFluxBackend(
        settings=MlxFluxSettings(quantize=8),
        pipeline=fake_model,
        runtime=runtime,
    )
    studio = Studio(backend, preset="mlx-flux2-klein-edit@1")
    source_image = Image.new("RGB", (128, 96), (245, 240, 232))
    prepared = studio.prepare(source_image, max_side=128)
    seeds = (HERITAGE_SEED_63BIT, 42)

    study = studio.explore(
        prepared,
        intent=Intent("Turn this sketch into a sunlit architectural pavilion"),
        outputs=2,
        seed_plan=SeedPlan.explicit(seeds),
    )
    assert study.backend == "mlx-flux2-klein"
    assert tuple(candidate.seed for candidate in study.candidates) == seeds

    export_dir = tmp_path / "mlx-explore-export"
    manifest_path = study.export(export_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["backend"] == "mlx-flux2-klein"
    assert manifest["candidates"][0]["backend_metadata"] == {
        "backend": "mlx-flux2-klein",
        "device": "mlx",
        "mlx_peak_memory_mb": 3072.0,
        "quantize": 8,
        "sequential": True,
    }
    assert str(tmp_path) not in json.dumps(manifest)

    report = studio.replay(manifest_path, mode="strict")
    assert report.replayed is True
    assert report.exact_candidate_match is True
    assert report.drift == ()
    assert report.study is not None
    assert report.study.backend == "mlx-flux2-klein"
    assert tuple(c.seed for c in report.study.candidates) == seeds

    # Verify variation -> export -> strict replay roundtrip as well.
    varied = studio.vary(
        study.candidates[0],
        outputs=2,
        strength=VariationStrength.BALANCED,
        locks=("structure",),
        seed_plan=SeedPlan.explicit((1001, 1002)),
    )
    varied_manifest = varied.export(tmp_path / "mlx-vary-export")
    varied_report = studio.replay(varied_manifest, mode="strict")
    assert varied_report.replayed is True
    assert varied_report.exact_candidate_match is True
    assert varied_report.drift == ()
    assert varied_report.study is not None
    assert tuple(c.seed for c in varied_report.study.candidates) == (1001, 1002)
