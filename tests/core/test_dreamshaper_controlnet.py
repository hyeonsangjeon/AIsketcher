from __future__ import annotations

import importlib
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image, ImageDraw

from aisketcher import DiffusersBackend, ValidationError
from aisketcher.backends import DiffusersGenerationCancelled, _DiffusersRuntime
from aisketcher.controls import prepare as prepare_sketch
from aisketcher.models import (
    CapabilityReport,
    GenerationRequest,
    ModelReference,
    ResolvedRecipe,
    StructureMode,
)

DREAMSHAPER_BASE_REV = "1111111111111111111111111111111111111111"
SD15_CANNY_REV = "2222222222222222222222222222222222222222"
SDXL_BASE_REV = "462165984030d82259a11f4367a4eed129e94a7b"
SDXL_CANNY_REV = "edd85f64c5f87dfb6d73762949d9daca16389518"


class FakeGenerator:
    def __init__(self, device: str) -> None:
        self.device = device
        self.seed = -1

    def manual_seed(self, seed: int) -> FakeGenerator:
        self.seed = seed
        return self


class FakeFinite:
    def __init__(self, value: bool) -> None:
        self.value = value

    def all(self) -> FakeFinite:
        return self

    def item(self) -> bool:
        return self.value


class FakeNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.device: str | None = None
        self.dtype: str | None = None

    def to(self, *, device: str, dtype: str) -> FakeTensor:
        self.device = device
        self.dtype = dtype
        return self

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    def __truediv__(self, value: float) -> FakeTensor:
        return FakeTensor(self.values / value)

    def __mul__(self, value: float) -> FakeTensor:
        return FakeTensor(self.values * value)

    def __sub__(self, other: FakeTensor) -> FakeTensor:
        return FakeTensor(self.values - other.values)


class FakeMPSBackend:
    @staticmethod
    def is_available() -> bool:
        return True


class FakeMPSRuntime:
    synchronize_calls: ClassVar[int] = 0
    empty_cache_calls: ClassVar[int] = 0

    @classmethod
    def reset(cls) -> None:
        cls.synchronize_calls = 0
        cls.empty_cache_calls = 0

    @classmethod
    def synchronize(cls) -> None:
        cls.synchronize_calls += 1

    @classmethod
    def empty_cache(cls) -> None:
        cls.empty_cache_calls += 1


class FakeCUDARuntime:
    synchronize_calls: ClassVar[int] = 0
    empty_cache_calls: ClassVar[int] = 0

    @classmethod
    def reset(cls) -> None:
        cls.synchronize_calls = 0
        cls.empty_cache_calls = 0

    @staticmethod
    def is_available() -> bool:
        return True

    @classmethod
    def synchronize(cls) -> None:
        cls.synchronize_calls += 1

    @classmethod
    def empty_cache(cls) -> None:
        cls.empty_cache_calls += 1


class UnavailableCUDA:
    @staticmethod
    def is_available() -> bool:
        return False


class FakeMPSTorch:
    cuda = UnavailableCUDA()
    backends = SimpleNamespace(mps=FakeMPSBackend())
    Generator = FakeGenerator
    mps = FakeMPSRuntime
    float16 = "float16"
    float32 = "float32"

    @staticmethod
    def isfinite(tensor: FakeTensor) -> FakeFinite:
        return FakeFinite(bool(np.isfinite(tensor.values).all()))

    @staticmethod
    def no_grad() -> FakeNoGrad:
        return FakeNoGrad()


class FakeCUDATorch(FakeMPSTorch):
    cuda = FakeCUDARuntime


class FakeSchedulerInstance:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.config = {"kind": kind}


class FakeUniPCScheduler:
    from_config_calls: ClassVar[list[dict[str, Any]]] = []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FakeSchedulerInstance:
        cls.from_config_calls.append(dict(config))
        return FakeSchedulerInstance("unipc")


class FakePNDMScheduler:
    from_config_calls: ClassVar[list[dict[str, Any]]] = []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FakeSchedulerInstance:
        cls.from_config_calls.append(dict(config))
        return FakeSchedulerInstance("pndm")


class FakeLatentDistribution:
    def __init__(self, vae: FakeSD15VAE, shape: tuple[int, ...]) -> None:
        self.vae = vae
        self.shape = shape

    def sample(self, *, generator: FakeGenerator) -> FakeTensor:
        self.vae.sample_generators.append(generator)
        return FakeTensor(np.full(self.shape, (generator.seed % 13) + 1.0, dtype=np.float32))


class FakeSD15VAE:
    def __init__(self, *, finite: bool = True, scaling_factor: float = 0.18215) -> None:
        self.device = "mps"
        self.dtype = FakeMPSTorch.float16
        self.to_calls: list[dict[str, str]] = []
        self.decode_inputs: list[FakeTensor] = []
        self.encode_inputs: list[FakeTensor] = []
        self.sample_generators: list[FakeGenerator] = []
        self.finite = finite
        self.config = SimpleNamespace(
            latents_mean=None,
            latents_std=None,
            scaling_factor=scaling_factor,
        )

    def to(self, *, device: str, dtype: str) -> FakeSD15VAE:
        self.device = device
        self.dtype = dtype
        self.to_calls.append({"device": device, "dtype": dtype})
        return self

    def decode(self, latents: FakeTensor, *, return_dict: bool) -> tuple[FakeTensor]:
        assert return_dict is False
        self.decode_inputs.append(latents)
        fill = 1.0 if self.finite else np.nan
        return (FakeTensor(np.full((1, 3, 64, 96), fill, dtype=np.float32)),)

    def encode(self, image: FakeTensor) -> SimpleNamespace:
        self.encode_inputs.append(image)
        height, width = image.shape[-2:]
        return SimpleNamespace(
            latent_dist=FakeLatentDistribution(self, (1, 4, height // 8, width // 8))
        )


class FakeImageProcessor:
    def __init__(self) -> None:
        self.preprocess_inputs: list[Image.Image] = []

    def preprocess(self, image: Image.Image, *, height: int, width: int) -> FakeTensor:
        self.preprocess_inputs.append(image)
        return FakeTensor(np.ones((1, 3, height, width), dtype=np.float32))

    def postprocess(self, _decoded: FakeTensor, *, output_type: str) -> list[Image.Image]:
        assert output_type == "pil"
        return [Image.new("RGB", (96, 64), (70, 120, 180))]


class RecordingPipeline:
    kind: ClassVar[str] = "base"
    load_calls: ClassVar[list[tuple[str, str | None, dict[str, Any]]]] = []
    instances: ClassVar[list[RecordingPipeline]] = []

    def __init__(self) -> None:
        self.scheduler = FakeSchedulerInstance("initial")
        self.call_kwargs: list[dict[str, Any]] = []
        self.device: str | None = None
        self.device_history: list[str] = []
        self.attention_slicing = False
        self.freed_hooks = False
        self._interrupt = False

    @classmethod
    def reset_records(cls) -> None:
        cls.load_calls = []
        cls.instances = []

    @classmethod
    def from_pretrained(
        cls, location: str, revision: str | None = None, **kwargs: Any
    ) -> RecordingPipeline:
        cls.load_calls.append((location, revision, dict(kwargs)))
        instance = cls()
        cls.instances.append(instance)
        return instance

    def enable_attention_slicing(self) -> None:
        self.attention_slicing = True

    def maybe_free_model_hooks(self) -> None:
        self.freed_hooks = True

    def to(self, device: str) -> RecordingPipeline:
        self.device = device
        self.device_history.append(device)
        return self

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        self.call_kwargs.append(kwargs)
        seed = kwargs["generator"].seed
        size = (kwargs["width"], kwargs["height"])
        return SimpleNamespace(images=[Image.new("RGB", size, ((seed % 200) + 20, 50, 80))])


class FakeSDXLTxt2ImgPipeline(RecordingPipeline):
    kind: ClassVar[str] = "sdxl-txt2img"


class FakeSDXLImg2ImgPipeline(RecordingPipeline):
    kind: ClassVar[str] = "sdxl-img2img"


class FakeSD15Txt2ImgPipeline(RecordingPipeline):
    kind: ClassVar[str] = "sd15-txt2img"


class FakeSD15Img2ImgPipeline(RecordingPipeline):
    kind: ClassVar[str] = "sd15-img2img"


class FakeMPSSD15Pipeline(RecordingPipeline):
    kind: ClassVar[str] = "sd15-mps"
    next_finite_latents: ClassVar[list[bool]] = []
    before_step_hook: ClassVar[Any] = None

    def __init__(self, *, finite_decode: bool = True, finite_latents: bool = True) -> None:
        super().__init__()
        self.vae = FakeSD15VAE(finite=finite_decode, scaling_factor=0.18215)
        self.image_processor = FakeImageProcessor()
        self.finite_latents = (
            self.next_finite_latents.pop(0) if self.next_finite_latents else finite_latents
        )

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        self.call_kwargs.append(kwargs)
        assert kwargs["output_type"] == "latent"
        fill = 1.8215 if self.finite_latents else np.nan
        latents = FakeTensor(np.full((1, 4, 8, 12), fill, dtype=np.float32))
        if callable(self.before_step_hook):
            self.before_step_hook()
        callback = kwargs["callback_on_step_end"]
        callback_kwargs = callback(self, 0, 999, {"latents": latents})
        return SimpleNamespace(images=callback_kwargs["latents"])


class FakeControlNet:
    load_calls: ClassVar[list[tuple[str, str | None, dict[str, Any]]]] = []

    @classmethod
    def reset_records(cls) -> None:
        cls.load_calls = []

    @classmethod
    def from_pretrained(cls, location: str, revision: str | None = None, **kwargs: Any) -> object:
        cls.load_calls.append((location, revision, dict(kwargs)))
        return SimpleNamespace(location=location, revision=revision, kwargs=dict(kwargs))


class FakeAutoImg2Img:
    sources: ClassVar[list[RecordingPipeline]] = []
    created: ClassVar[list[RecordingPipeline]] = []

    @classmethod
    def reset_records(cls) -> None:
        cls.sources = []
        cls.created = []

    @classmethod
    def from_pipe(cls, source: RecordingPipeline) -> RecordingPipeline:
        cls.sources.append(source)
        derived = RecordingPipeline()
        derived.scheduler = source.scheduler
        cls.created.append(derived)
        return derived


class FakeAutoTxt2Img(FakeAutoImg2Img):
    pass


def reset_all_fakes() -> None:
    FakeControlNet.reset_records()
    FakeSDXLTxt2ImgPipeline.reset_records()
    FakeSDXLImg2ImgPipeline.reset_records()
    FakeSD15Txt2ImgPipeline.reset_records()
    FakeSD15Img2ImgPipeline.reset_records()
    FakeMPSSD15Pipeline.reset_records()
    FakeMPSSD15Pipeline.next_finite_latents = []
    FakeMPSSD15Pipeline.before_step_hook = None
    FakeAutoImg2Img.reset_records()
    FakeAutoTxt2Img.reset_records()
    FakeUniPCScheduler.from_config_calls.clear()
    FakePNDMScheduler.from_config_calls.clear()
    FakeMPSRuntime.reset()
    FakeCUDARuntime.reset()


def make_runtime(
    *,
    torch: Any = FakeCUDATorch,
    sd15_txt2img_cls: Any = FakeSD15Txt2ImgPipeline,
    sd15_img2img_cls: Any = FakeSD15Img2ImgPipeline,
) -> _DiffusersRuntime:
    return _DiffusersRuntime(
        torch=torch,
        controlnet_cls=FakeControlNet,
        txt2img_cls=FakeSDXLTxt2ImgPipeline,
        img2img_cls=FakeSDXLImg2ImgPipeline,
        auto_txt2img_cls=FakeAutoTxt2Img,
        auto_img2img_cls=FakeAutoImg2Img,
        scheduler_cls=FakeUniPCScheduler,
        sd15_txt2img_cls=sd15_txt2img_cls,
        sd15_img2img_cls=sd15_img2img_cls,
        pndm_scheduler_cls=FakePNDMScheduler,
    )


def make_sketch() -> Image.Image:
    image = Image.new("RGB", (96, 64), "white")
    ImageDraw.Draw(image).line((6, 54, 48, 8, 90, 54), fill="black", width=3)
    return image


def make_request(
    *,
    preset: str = "dreamshaper-canny@1",
    models: tuple[ModelReference, ...] | None = None,
    scheduler: str = "pndm",
    seeds: tuple[int, ...] = (42,),
    init_image: Image.Image | None = None,
    denoise_strength: float | None = None,
) -> GenerationRequest:
    prepared = prepare_sketch(make_sketch(), max_side=96)
    resolved_models = models or (
        ModelReference(
            repo_id="Lykon/dreamshaper-8",
            revision=DREAMSHAPER_BASE_REV,
            role="base-sd15",
        ),
        ModelReference(
            repo_id="lllyasviel/sd-controlnet-canny",
            revision=SD15_CANNY_REV,
            role="controlnet-sd15",
        ),
    )
    recipe = ResolvedRecipe(
        preset=preset,
        prompt="storybook cottage",
        profile="graphic_design",
        structure=StructureMode.BALANCED,
        width=prepared.prepared_size[0],
        height=prepared.prepared_size[1],
        steps=20,
        guidance_scale=7.0,
        control_strength=0.8,
        scheduler=scheduler,
        negative_prompt="blurry",
        models=resolved_models,
        capability_report=CapabilityReport(backend="diffusers"),
    )
    return GenerationRequest(
        prepared=prepared,
        recipe=recipe,
        seeds=seeds,
        init_image=init_image,
        denoise_strength=denoise_strength,
    )


def sdxl_models(
    base_repo: str = "stabilityai/stable-diffusion-xl-base-1.0",
    control_repo: str = "diffusers/controlnet-canny-sdxl-1.0-small",
) -> tuple[ModelReference, ...]:
    return (
        ModelReference(repo_id=base_repo, revision=SDXL_BASE_REV, role="base"),
        ModelReference(repo_id=control_repo, revision=SDXL_CANNY_REV, role="controlnet"),
    )


def test_capabilities_advertise_unipc_and_pndm_and_runtime_imports_sd15_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = DiffusersBackend(device="cuda")
    assert backend.capabilities.schedulers == ("unipc", "pndm")

    fake_torch = ModuleType("torch")
    fake_diffusers = ModuleType("diffusers")
    sentinels = {
        "ControlNetModel": object(),
        "StableDiffusionXLControlNetPipeline": object(),
        "StableDiffusionXLControlNetImg2ImgPipeline": object(),
        "AutoPipelineForText2Image": object(),
        "AutoPipelineForImage2Image": object(),
        "UniPCMultistepScheduler": object(),
        "StableDiffusionControlNetPipeline": object(),
        "StableDiffusionControlNetImg2ImgPipeline": object(),
        "PNDMScheduler": object(),
    }
    for attr, value in sentinels.items():
        setattr(fake_diffusers, attr, value)

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> ModuleType:
        if name == "torch":
            return fake_torch
        if name == "diffusers":
            return fake_diffusers
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    imported = backend._import_runtime()
    assert imported.sd15_txt2img_cls is sentinels["StableDiffusionControlNetPipeline"]
    assert imported.sd15_img2img_cls is sentinels["StableDiffusionControlNetImg2ImgPipeline"]
    assert imported.pndm_scheduler_cls is sentinels["PNDMScheduler"]
    assert imported.scheduler_cls is sentinels["UniPCMultistepScheduler"]


def test_sd15_txt2img_selection_omits_controlnet_variant_and_disables_safety_checker() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)

    results = backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert len(results) == 1
    assert len(FakeControlNet.load_calls) == 1
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
    assert len(FakeSDXLTxt2ImgPipeline.load_calls) == 0

    cn_location, cn_rev, cn_kwargs = FakeControlNet.load_calls[0]
    assert cn_location == "lllyasviel/sd-controlnet-canny"
    assert cn_rev == SD15_CANNY_REV
    assert "variant" not in cn_kwargs
    assert cn_kwargs["torch_dtype"] == FakeCUDATorch.float16
    assert cn_kwargs["use_safetensors"] is True
    assert cn_kwargs["trust_remote_code"] is False

    base_location, base_rev, base_kwargs = FakeSD15Txt2ImgPipeline.load_calls[0]
    assert base_location == "Lykon/dreamshaper-8"
    assert base_rev == DREAMSHAPER_BASE_REV
    assert base_kwargs["variant"] == "fp16"
    assert base_kwargs["safety_checker"] is None
    assert base_kwargs["feature_extractor"] is None
    assert base_kwargs["requires_safety_checker"] is False
    assert base_kwargs["torch_dtype"] == FakeCUDATorch.float16
    assert base_kwargs["use_safetensors"] is True
    assert base_kwargs["trust_remote_code"] is False

    assert backend._pipeline is not None
    assert backend._pipeline.scheduler.kind == "pndm"
    assert backend._loaded_preset == "dreamshaper-canny@1"


def test_sd15_img2img_direct_load_uses_sd15_img2img_pipeline_and_no_safety_checker() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)
    init = Image.new("RGB", (96, 64), (100, 120, 140))

    results = backend.generate(
        make_request(
            preset="dreamshaper-canny@1",
            scheduler="pndm",
            init_image=init,
            denoise_strength=0.35,
        )
    )
    assert len(results) == 1
    assert len(FakeSD15Img2ImgPipeline.load_calls) == 1
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 0
    assert len(FakeSDXLImg2ImgPipeline.load_calls) == 0
    assert "variant" not in FakeControlNet.load_calls[0][2]
    base_kwargs = FakeSD15Img2ImgPipeline.load_calls[0][2]
    assert base_kwargs["variant"] == "fp16"
    assert base_kwargs["safety_checker"] is None
    assert base_kwargs["feature_extractor"] is None
    assert base_kwargs["requires_safety_checker"] is False
    assert backend._variation_pipeline is not None
    assert backend._variation_pipeline.call_kwargs[0]["strength"] == 0.35


def test_sd15_cpu_fp32_uses_fp16_base_variant_and_omits_controlnet_variant() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cpu", allow_cpu=True, local_files_only=False)
    backend._runtime = make_runtime(torch=FakeMPSTorch)

    results = backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="unipc"))
    assert len(results) == 1
    cn_kwargs = FakeControlNet.load_calls[0][2]
    base_kwargs = FakeSD15Txt2ImgPipeline.load_calls[0][2]
    assert "variant" not in cn_kwargs
    assert base_kwargs["variant"] == "fp16"
    assert cn_kwargs["torch_dtype"] == FakeMPSTorch.float32
    assert base_kwargs["torch_dtype"] == FakeMPSTorch.float32
    assert base_kwargs["safety_checker"] is None
    assert base_kwargs["requires_safety_checker"] is False


@pytest.mark.parametrize(
    ("preset", "models", "expected_sd15"),
    [
        (
            "dreamshaper-canny@1",
            (
                ModelReference("custom/base", DREAMSHAPER_BASE_REV, "base"),
                ModelReference("custom/control", SD15_CANNY_REV, "controlnet"),
            ),
            True,
        ),
        (
            "custom-sd15@1",
            (
                ModelReference("custom/base", DREAMSHAPER_BASE_REV, "base-sd15"),
                ModelReference("custom/control", SD15_CANNY_REV, "controlnet-sd15"),
            ),
            True,
        ),
        (
            "custom-preset@1",
            (
                ModelReference("Lykon/dreamshaper-8", DREAMSHAPER_BASE_REV, "base"),
                ModelReference("custom/control", SD15_CANNY_REV, "controlnet"),
            ),
            True,
        ),
        (
            "custom-preset@1",
            (
                ModelReference("custom/base", DREAMSHAPER_BASE_REV, "base"),
                ModelReference("lllyasviel/sd-controlnet-canny", SD15_CANNY_REV, "controlnet"),
            ),
            True,
        ),
        (
            "sdxl-canny-lite@1",
            sdxl_models(),
            False,
        ),
        (
            "dreamshaper-xl-canny@1",
            sdxl_models("Lykon/dreamshaper-xl-1-0", "diffusers/controlnet-canny-sdxl-1.0"),
            False,
        ),
        (
            "juggernaut-xl-canny@1",
            sdxl_models("RunDiffusion/Juggernaut-XL-v9", "diffusers/controlnet-canny-sdxl-1.0"),
            False,
        ),
    ],
)
def test_architecture_detection_routes_sd15_and_sdxl_presets(
    preset: str,
    models: tuple[ModelReference, ...],
    expected_sd15: bool,
) -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)

    backend.generate(make_request(preset=preset, models=models, scheduler="unipc"))

    if expected_sd15:
        assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
        assert len(FakeSDXLTxt2ImgPipeline.load_calls) == 0
        assert "variant" not in FakeControlNet.load_calls[0][2]
        assert FakeSD15Txt2ImgPipeline.load_calls[0][2]["safety_checker"] is None
        assert FakeSD15Txt2ImgPipeline.load_calls[0][2]["requires_safety_checker"] is False
    else:
        assert len(FakeSDXLTxt2ImgPipeline.load_calls) == 1
        assert len(FakeSD15Txt2ImgPipeline.load_calls) == 0
        assert FakeControlNet.load_calls[0][2]["variant"] == "fp16"
        sdxl_kwargs = FakeSDXLTxt2ImgPipeline.load_calls[0][2]
        assert sdxl_kwargs["variant"] == "fp16"
        assert "safety_checker" not in sdxl_kwargs
        assert "feature_extractor" not in sdxl_kwargs
        assert "requires_safety_checker" not in sdxl_kwargs


def test_missing_compatible_roles_raises_validation_error() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)
    bad_models = (
        ModelReference("black-forest-labs/FLUX.2-klein-4B", SDXL_BASE_REV, "base-edit"),
        ModelReference("black-forest-labs/FLUX.2-small-decoder", SDXL_CANNY_REV, "decoder"),
    )
    with pytest.raises(ValidationError, match="compatible base"):
        backend.generate(make_request(preset="flux2-klein-edit@1", models=bad_models))


def test_configure_pipeline_selects_pndm_or_unipc_scheduler() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda")
    rt = make_runtime(torch=FakeCUDATorch)
    pndm_pipe = RecordingPipeline()
    unipc_pipe = RecordingPipeline()

    backend._configure_pipeline(pndm_pipe, rt, "cuda", scheduler_name="pndm")
    backend._configure_pipeline(unipc_pipe, rt, "cuda")

    assert pndm_pipe.scheduler.kind == "pndm"
    assert pndm_pipe.device == "cuda"
    assert pndm_pipe.attention_slicing is True
    assert unipc_pipe.scheduler.kind == "unipc"
    assert unipc_pipe.device == "cuda"
    assert unipc_pipe.attention_slicing is True


def test_scheduler_selection_and_live_switching_without_reloading_pipeline() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)

    # Initial load with PNDM
    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
    assert backend._pipeline.scheduler.kind == "pndm"
    assert len(FakePNDMScheduler.from_config_calls) == 1
    assert len(FakeUniPCScheduler.from_config_calls) == 0

    # Repeating the same scheduler does not redundantly reconfigure or reload
    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
    assert len(FakePNDMScheduler.from_config_calls) == 1
    assert len(FakeUniPCScheduler.from_config_calls) == 0

    # Switching cached pipeline from PNDM -> UniPC reconfigures scheduler in place
    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="unipc"))
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
    assert backend._pipeline.scheduler.kind == "unipc"
    assert len(FakeUniPCScheduler.from_config_calls) == 1

    # Switching back UniPC -> PNDM reconfigures scheduler in place again
    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 1
    assert backend._pipeline.scheduler.kind == "pndm"
    assert len(FakePNDMScheduler.from_config_calls) == 2

    # Variation pipeline created via from_pipe honors scheduler and switches cleanly too
    init = Image.new("RGB", (96, 64), (100, 120, 140))
    backend.generate(
        make_request(preset="dreamshaper-canny@1", scheduler="unipc", init_image=init)
    )
    assert backend._variation_pipeline is not None
    assert backend._variation_pipeline.scheduler.kind == "unipc"
    assert len(FakeUniPCScheduler.from_config_calls) == 2

    backend.generate(
        make_request(preset="dreamshaper-canny@1", scheduler="pndm", init_image=init)
    )
    assert backend._variation_pipeline.scheduler.kind == "pndm"
    assert len(FakePNDMScheduler.from_config_calls) == 3


def test_preset_switching_unloads_and_resets_cached_pipelines_cleanly() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="cuda", local_files_only=False)
    backend._runtime = make_runtime(torch=FakeCUDATorch)
    init = Image.new("RGB", (96, 64), (90, 110, 130))

    # 1. Load SDXL txt2img and derive variation pipeline
    backend.generate(
        make_request(preset="sdxl-canny-lite@1", models=sdxl_models(), scheduler="unipc")
    )
    sdxl_txt2img = backend._pipeline
    backend.generate(
        make_request(
            preset="sdxl-canny-lite@1",
            models=sdxl_models(),
            scheduler="unipc",
            init_image=init,
        )
    )
    sdxl_img2img = backend._variation_pipeline
    assert sdxl_txt2img is not None
    assert sdxl_img2img is not None
    assert backend._loaded_preset == "sdxl-canny-lite@1"

    # 2. Switch to SD 1.5 preset -> unloads both SDXL pipelines and cleans CUDA cache
    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert sdxl_txt2img.device == "cpu"
    assert sdxl_txt2img.freed_hooks is True
    assert sdxl_img2img.device == "cpu"
    assert sdxl_img2img.freed_hooks is True
    assert FakeCUDARuntime.synchronize_calls >= 1
    assert FakeCUDARuntime.empty_cache_calls >= 1
    assert backend._variation_pipeline is None
    assert backend._loaded_preset == "dreamshaper-canny@1"
    assert isinstance(backend._pipeline, FakeSD15Txt2ImgPipeline)
    sd15_txt2img = backend._pipeline

    # 3. Switch back to SDXL -> unloads SD 1.5 pipeline and loads fresh SDXL pipeline
    backend.generate(
        make_request(preset="sdxl-canny-lite@1", models=sdxl_models(), scheduler="unipc")
    )
    assert sd15_txt2img.device == "cpu"
    assert sd15_txt2img.freed_hooks is True
    assert isinstance(backend._pipeline, FakeSDXLTxt2ImgPipeline)
    assert backend._pipeline is not sdxl_txt2img
    assert backend._loaded_preset == "sdxl-canny-lite@1"


def test_injected_pipeline_is_preserved_across_preset_changes() -> None:
    reset_all_fakes()
    injected = RecordingPipeline()
    backend = DiffusersBackend(device="cuda", pipeline=injected)
    backend._runtime = make_runtime(torch=FakeCUDATorch)

    backend.generate(
        make_request(preset="sdxl-canny-lite@1", models=sdxl_models(), scheduler="unipc")
    )
    assert injected.scheduler.kind == "unipc"

    backend.generate(make_request(preset="dreamshaper-canny@1", scheduler="pndm"))
    assert backend._pipeline is injected
    assert injected.scheduler.kind == "pndm"
    assert len(FakeSD15Txt2ImgPipeline.load_calls) == 0


def test_mps_fp32_vae_decode_and_variation_encode_work_on_sd15() -> None:
    reset_all_fakes()
    backend = DiffusersBackend(device="mps", local_files_only=False)
    backend._runtime = make_runtime(
        torch=FakeMPSTorch,
        sd15_txt2img_cls=FakeMPSSD15Pipeline,
        sd15_img2img_cls=FakeMPSSD15Pipeline,
    )

    results = backend.generate(
        make_request(preset="dreamshaper-canny@1", scheduler="pndm", seeds=(77,))
    )
    assert len(results) == 1
    assert results[0].metadata["vae_dtype"] == "float32"
    assert results[0].metadata["mps_retries"] == 0
    assert results[0].metadata["mps_isolated"] is True

    txt_pipe = FakeMPSSD15Pipeline.instances[0]
    assert txt_pipe.scheduler.kind == "pndm"
    assert txt_pipe.call_kwargs[0]["output_type"] == "latent"
    assert txt_pipe.call_kwargs[0]["callback_on_step_end_tensor_inputs"] == ["latents"]
    assert txt_pipe.vae.dtype == FakeMPSTorch.float32
    assert txt_pipe.vae.device == "cpu"
    assert all(call["dtype"] == FakeMPSTorch.float32 for call in txt_pipe.vae.to_calls)
    # SD 1.5 scaling_factor (0.18215) divided 1.8215 -> ~10.0 before VAE decode
    assert np.allclose(txt_pipe.vae.decode_inputs[0].values, 10.0, atol=1e-4)
    assert FakeMPSRuntime.synchronize_calls >= 2
    assert FakeMPSRuntime.empty_cache_calls >= 2

    # Variation on MPS pre-encodes init image on CPU in fp32 with the generation RNG
    init = Image.new("RGB", (96, 64), (120, 140, 160))
    var_results = backend.generate(
        make_request(
            preset="dreamshaper-canny@1",
            scheduler="pndm",
            seeds=(88,),
            init_image=init,
            denoise_strength=0.4,
        )
    )
    assert len(var_results) == 1
    assert var_results[0].metadata["vae_dtype"] == "float32"
    img_pipe = FakeMPSSD15Pipeline.instances[1]
    var_call = img_pipe.call_kwargs[0]
    assert isinstance(var_call["image"], FakeTensor)
    assert var_call["image"].shape == (1, 4, 8, 12)
    assert var_call["image"].device == "cpu"
    assert var_call["image"].dtype == FakeMPSTorch.float32
    assert img_pipe.vae.encode_inputs[0].device == "cpu"
    assert img_pipe.vae.encode_inputs[0].dtype == FakeMPSTorch.float32
    assert img_pipe.vae.sample_generators == [var_call["generator"]]
    assert var_call["generator"].seed == 88


def test_mps_sd15_retries_once_on_nonfinite_latents_and_cancels_without_retrying() -> None:
    reset_all_fakes()
    FakeMPSSD15Pipeline.next_finite_latents = [False, True]
    backend = DiffusersBackend(device="mps", local_files_only=False)
    backend._runtime = make_runtime(
        torch=FakeMPSTorch,
        sd15_txt2img_cls=FakeMPSSD15Pipeline,
        sd15_img2img_cls=FakeMPSSD15Pipeline,
    )

    recovered = backend.generate(
        make_request(preset="dreamshaper-canny@1", scheduler="pndm", seeds=(99,))
    )
    assert len(recovered) == 1
    assert recovered[0].metadata["mps_retries"] == 1
    assert len(FakeMPSSD15Pipeline.instances) == 2
    assert FakeMPSSD15Pipeline.instances[0].device == "cpu"

    # Cancellation during MPS denoising must raise immediately without triggering reload/retry
    reset_all_fakes()
    cancel_backend = DiffusersBackend(device="mps", local_files_only=False)
    cancel_backend._runtime = make_runtime(
        torch=FakeMPSTorch,
        sd15_txt2img_cls=FakeMPSSD15Pipeline,
        sd15_img2img_cls=FakeMPSSD15Pipeline,
    )
    FakeMPSSD15Pipeline.before_step_hook = cancel_backend.request_cancel

    with pytest.raises(DiffusersGenerationCancelled, match="cancelled"):
        cancel_backend.generate(
            make_request(preset="dreamshaper-canny@1", scheduler="pndm", seeds=(123,))
        )
    assert len(FakeMPSSD15Pipeline.instances) == 1
    assert FakeMPSSD15Pipeline.instances[0]._interrupt is False
