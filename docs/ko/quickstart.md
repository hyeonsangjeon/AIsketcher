# 한국어 빠른 시작

AIsketcher는 한 장의 스케치에서 여러 디자인 방향을 탐색하고, 선택한
결과의 시드·계보·모델 revision·재현 정보를 함께 보존하는 Python
도구입니다. 0.5.0부터는 복원된 클래식 Canny 품질(`dreamshaper-canny@1`),
네이티브 Apple Silicon MLX 백엔드, 그리고 의존성 없는 stdio MCP 서버를
함께 제공합니다.

```text
준비 → 탐색 → 선택 → 변형 → 내보내기 → 재현
```

[![18초 AIsketcher v0.5 데모 애니메이션: 준비, 4시드 탐색, 구조 잠금 변형, 엄격 재현, MCP](../assets/aisketcher-v05-demo.gif)](../assets/aisketcher-v05-demo.gif)

*실제 Apple M6 출력으로 제작한 18초 데모입니다. 준비 → 4시드 탐색 → 구조
잠금 변형 → 엄격 재현 + MCP 흐름을 한눈에 볼 수 있습니다.*

[![한국어 AIsketcher Studio에서 원본 스케치, 선택 결과, 네 개 방향과 기록 설정을 보여주는 실제 화면](../assets/aisketcher-studio-guided-sample-ko.jpg)](../assets/aisketcher-studio-guided-sample-ko.jpg)

*모델 다운로드 없이 열리는 실제 한국어 가이드 스터디 화면입니다. 이미지를
누르면 크게 볼 수 있습니다.*

## 1. 모델 없이 실제 스터디 열기

```bash
python -m pip install "aisketcher==0.5.0"
aisketcher try
```

가장 먼저 권하는 실행 방법입니다. 패키지에 포함된 실제 스터디를
`127.0.0.1`의 한국어·영어 인터랙티브 화면으로 엽니다. 각 후보를 눌러
시드와 기록 정보를 볼 수 있습니다. GPU, 외부 네트워크 연결, Torch, Diffusers,
Gradio, MLX, 모델 다운로드가 필요 없고 사용 정보를 외부로 보내지 않습니다.
종료할 때는 터미널에서 `Ctrl+C`를 누르세요.

## 2. 필요한 기능만 설치하기

기본 SDK, 빠른 체험, stdio MCP 서버만 설치합니다.

```bash
python -m pip install "aisketcher==0.5.0"
```

가이드 스터디가 포함된 전체 Studio 화면을 추가합니다.

```bash
python -m pip install "aisketcher[demo]==0.5.0"
aisketcher init --language ko
aisketcher studio
```

Apple Silicon(macOS `arm64`)에서 네이티브 MLX 백엔드를 사용하려면 다음처럼
설치합니다.

```bash
python -m pip install "aisketcher[mlx]==0.5.0"
```

로컬 Diffusers 모델 생성과 Studio를 함께 사용하려면 다음처럼 설치합니다
(Apple Silicon에서 MLX까지 모두 쓰려면 `aisketcher[local,mlx,demo]==0.5.0`).

```bash
python -m pip install "aisketcher[local,demo]==0.5.0"
aisketcher init --language ko
aisketcher studio
```

`init`은 버전이 명시된 YAML 설정 원장을 처음 한 번 만들며 모델을 받지
않습니다. 기존 파일은 보호합니다. 프로젝트별 파일이 필요할 때만
`--path`를 사용하세요. 자세한 내용은
[환경설정 레퍼런스](../reference/configuration.md)에 있습니다.

## 3. 복원된 클래식 기본값(`dreamshaper-canny@1`)과 모델 역할

v0.2~v0.4에서 2023년 `Lykon/DreamShaper` 대신 순정
`stabilityai/stable-diffusion-xl-base-1.0`을 사용하면서 Canny 결과물이
탁하고 대비가 떨어지는 시각적 퇴행이 있었습니다. 0.5.0에서는 핀 고정된
**`dreamshaper-canny@1`**(`Lykon/dreamshaper-8` +
`lllyasviel/sd-controlnet-canny`, 3.58 GB)으로 클래식 구조 잠금 기본값을
복원했고, 고해상도용 **`juggernaut-xl-canny@1`**(9.44 GB)과 Apple Silicon
네이티브 **`mlx-flux2-klein-edit@1`**(15.98 GB)을 추가했습니다.

[![시드 6764547109648557242 기준 5패널 화질 비교: 원본 스케치, 2023 Lykon/DreamShaper, v0.2~v0.4 SDXL Base 퇴행, v0.5 DreamShaper 8 Canny, v0.5 MLX FLUX.2 4-bit](../assets/v05-quality-qa/seed-6764547109648557242-comparison.png)](../assets/v05-quality-qa/seed-6764547109648557242-comparison.png)

*동일 헤리티지 시드 `6764547109648557242`(768×576, Canny 140/160) 5패널 비교:
원본 스케치 · 2023 Lykon/DreamShaper · v0.2~v0.4 SDXL Base 퇴행 · v0.5
DreamShaper 8 Canny · v0.5 MLX FLUX.2 4-bit.*

[![복원된 기본 프리셋 dreamshaper-canny@1 Apple M6 MPS 4시드 탐색 시트](../assets/v05-quality-qa/dreamshaper-canny-4seed.png)](../assets/v05-quality-qa/dreamshaper-canny-4seed.png)

*복원 기본 프리셋 `dreamshaper-canny@1` 4시드 탐색 결과(Apple M6 MPS · 35스텝
PNDM · 웜 35.7초/장 · 최대 RSS 2.86 GB · 엄격 재현 통과).*

- **클래식 구조 복원 · `dreamshaper-canny@1`**: 선명하고 생동감 있는
  스케치→일러스트 Canny 잠금(3.58 GB). Apple Silicon MPS와 CUDA 모두에서
  빠른 4시드 탐색에 적합합니다.
- **Apple Silicon MLX · `mlx-flux2-klein-edit@1`**: CUDA 없이 Apple Silicon
  Metal/MLX에서 동작하는 4스텝 참조 이미지 편집(15.98 GB, 기본 4-bit /
  8-bit 선택 가능). Canny 선 잠금 모델은 아닙니다.
- **고해상도 XL · `juggernaut-xl-canny@1`**: 순정 SDXL Base 대신 파인튜닝된
  Juggernaut XL v9 + SDXL Canny(9.44 GB).
- **빠른 편집 (CUDA) · `flux2-klein-edit@1`**: 16 GB NVIDIA T4에서 검증된
  4스텝 참조 이미지 편집(16.23 GB).
- **레거시 재현 · `sdxl-canny-lite@1` / `sdxl-canny@1`**: 기존 v0.2~v0.4
  매니페스트의 엄격 재현용으로 유지됩니다.

자세한 비교는 [모델 선택 가이드](../models/choosing-a-model.md)와
[Apple Silicon MLX 가이드](../guides/mlx-apple-silicon.md)를 참고하세요.

## 4. Apple Silicon M6 실측 속도·메모리 표

[![Apple Silicon MLX mlx-flux2-klein-edit@1 4-bit 4시드 탐색 디오라마 시트](../assets/v05-quality-qa/mlx-flux2-4bit-4seed.png)](../assets/v05-quality-qa/mlx-flux2-4bit-4seed.png)

*Apple Silicon MLX `mlx-flux2-klein-edit@1`(4-bit 기본) 4시드 탐색 결과(Apple M6
Metal 4 · 4스텝 · MLX 최대 10.10 GB · 엄격 재현 통과).*

실제 **Apple M6 (`Mac18,5`, 12코어 GPU, 24 GB 통합 메모리, Metal 4)**,
macOS Darwin 27.0.0, Python 3.12.15, `torch 2.15.0`, `diffusers 0.43.0`,
`mlx 0.32.5`, `mflux 0.24.0` 환경에서 측정한 수치입니다
(`docs/assets/pocket-kingdom/source.png` 768×576, Canny 140/160, 헤리티지 시드
`6764547109648557242` + 4시드 탐색 + 구조 잠금 subtle 변형 2장 +
`Studio.replay(..., mode="strict")`):

| 프리셋 | 백엔드 / 장치 | 다운로드 | 스텝 / 정밀도 | 콜드 + 1장 | 웜 (장당) | 변형 (장당) | 최대 메모리 | 엄격 재현 |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `dreamshaper-canny@1` | Diffusers / MPS | 3.58 GB | 35 steps PNDM · fp16 + fp32 VAE | 46.2 s | 35.7 s (4장: 142.6 s) | 19.3 s | 2.86 GB peak RSS | Pass (0 drift) |
| `mlx-flux2-klein-edit@1` (4-bit, 기본값) | MFLUX / MLX Metal 4 | 15.98 GB | 4 steps FlowMatch · 4-bit | 240.3 s\* | 61.6 s (denoise 28–36 s; 4장: 246.5 s) | 55.7 s | 10.10 GB MLX peak (2.78 GB RSS) | Pass (0 drift) |
| `mlx-flux2-klein-edit@1` (8-bit) | MFLUX / MLX Metal 4 | 15.98 GB | 4 steps FlowMatch · 8-bit | 81.5 s | 97.7 s (4장: 390.7 s) | 82.0 s | 11.61 GB MLX peak (2.78 GB RSS) | Pass (0 drift) |
| `juggernaut-xl-canny@1` | Diffusers / MPS | 9.44 GB | 30 steps UniPC · fp16 + fp32 VAE | 33.0 s (1장) | 24 GB MPS에서는 1장 생성 권장\*\* | — | — | Pass |

*\* 4-bit 콜드 시간에는 최초 Metal 셰이더 컴파일과 로드 시 4-bit 양자화가 포함됩니다. 이후 실행은 컴파일 캐시를 재사용합니다(8-bit 81.5 s 콜드 로드 참고).*

*\*\* 24 GB MPS에서 다중 시드 실행 시 시드별 파이프라인 재로드 격리가 통합 메모리에 부담을 줄 수 있습니다. Apple Silicon 다중 시드 탐색에는 `dreamshaper-canny@1` 또는 `mlx-flux2-klein-edit@1`을 사용하고, `juggernaut-xl-canny@1`은 CUDA 또는 단일 이미지 MPS 렌더에 사용하세요.*

## 5. 3줄 MCP 설정 가이드 (Claude Code · Codex CLI · Copilot CLI)

AIsketcher 0.5.0은 추가 MCP SDK 없이 Python 표준 라이브러리만으로 동작하는
stdio MCP 서버(`aisketcher mcp`)를 기본 포함합니다. 기본값은 오프라인이며
`--workspace-dir`로 파일 접근 범위를 작업 디렉터리로 제한합니다.

```bash
pip install aisketcher
claude mcp add aisketcher -- aisketcher mcp --workspace-dir .   # Claude Code
codex mcp add aisketcher -- aisketcher mcp --workspace-dir .    # Codex CLI
```

**GitHub Copilot CLI**(`~/.copilot/mcp-config.json`) 설정:

```json
{
  "mcpServers": {
    "aisketcher": {
      "command": "aisketcher",
      "args": ["mcp", "--workspace-dir", "."]
    }
  }
}
```

제공 도구 6종: `aisketcher_list_presets`, `aisketcher_prepare_sketch`,
`aisketcher_explore_seeds`, `aisketcher_vary_candidate`,
`aisketcher_inspect_manifest`, `aisketcher_replay_manifest`. 자세한 스키마와
보안 모델은 [MCP 서버 가이드](../guides/mcp.md)를 보세요.

## 6. Python에서 스터디 실행하기

```python
from aisketcher import Intent, PresetManager, SeedPlan, Studio

# 클래식 Canny는 "dreamshaper-canny@1", Apple Silicon MLX는 "mlx-flux2-klein-edit@1"
preset = "dreamshaper-canny@1"
models = PresetManager()
plan = models.plan_install(preset)
print(plan.download_bytes, plan.items, plan.license_notice)

if not plan.installed:
    models.install(preset, confirm=True)

studio = Studio.from_preset(preset, device="auto", preset_manager=models)
prepared = studio.prepare("sketch.jpg")

study = studio.explore(
    prepared,
    intent=Intent(
        prompt="종이 공예로 만든 귀여운 판타지 마을",
        model_prompt="A cute fantasy village made from layered paper craft",
        prompt_metadata={
            "detected_language": "ko",
            "status": "user-provided-model-prompt",
            "translator": None,
        },
        profile="graphic_design",
        structure="balanced",
    ),
    outputs=4,
    seed_plan=SeedPlan.scout(4),
)

selected = study.pick(1)
variations = studio.vary(
    selected,
    outputs=4,
    strength="subtle",
    locks=("structure",),
)
variations.export("design-study")
```

위 Python SDK 예제처럼 한국어 원문을 직접 사용할 때는 검토한 영어
`model_prompt`를 명시하세요. SDK 자체는 브리프를 자동 번역하지 않습니다.
한국어 Studio는 입력한 원문과 모델에 전달한 영어를 별도로 기록합니다.
고정된 로컬 도우미와 용어 보호 규칙을 사용하지만, 모든 한국어 표현을
완벽하게 번역한다고 보장하지는 않습니다.

## 작업 중 알아둘 점

- 가이드 스터디와 `aisketcher try`는 읽기 전용이며 모델을 받지 않습니다.
- 실제 모델 준비 전에는 repository, revision, 용량, 저장 위치, 라이선스를
  보여줍니다.
- 다운로드나 생성 중에는 새로고침 대신 **작업 중지**를 누르세요.
- 같은 브라우저 세션이 다시 연결되면 실행 중인 작업과 중지 버튼을
  복원합니다. 새로고침만으로 GPU 작업이 취소되지는 않습니다.
- `42.3 / 107.6초`는 `경과 시간 / 예상 시간`이지 강제 종료 시간이 아닙니다.
- 패키지 Studio는 `127.0.0.1`에만 열리는 로컬 1인용 도구입니다.

다음으로 [Apple Silicon MLX 가이드](../guides/mlx-apple-silicon.md),
[MCP 서버 가이드](../guides/mcp.md),
[전체 SDK 흐름](../sdk/workflow.md),
[시드와 출력 개수](../guides/seeds.md),
[환경설정](../reference/configuration.md),
[문제 해결](../guides/troubleshooting.md)을 읽어보세요.
