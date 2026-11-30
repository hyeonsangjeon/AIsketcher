from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from aisketcher import DiffusersBackend, __version__
from aisketcher.errors import ValidationError
from aisketcher.mcp_server import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MCP_PROTOCOL_VERSION,
    McpServer,
    McpServerConfig,
    list_tool_definitions,
    resolve_workspace_path,
    run_stdio_server,
)

EXPECTED_TOOLS = {
    "aisketcher_list_presets",
    "aisketcher_prepare_sketch",
    "aisketcher_explore_seeds",
    "aisketcher_vary_candidate",
    "aisketcher_inspect_manifest",
    "aisketcher_replay_manifest",
}


def _write_sketch(path: Path, size: tuple[int, int] = (256, 192)) -> Path:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 48, size[0] - 32, size[1] - 24), outline="black", width=4)
    draw.polygon(
        ((32, 48), (size[0] // 2, 12), (size[0] - 32, 48)),
        outline="black",
    )
    draw.ellipse((size[0] // 2 - 20, size[1] // 2, size[0] // 2 + 20, size[1] - 40), outline="black", width=3)
    image.save(path, format="PNG")
    return path


def _rpc_send(proc: subprocess.Popen[str], payload: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None
    assert proc.stdout is not None
    proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "MCP server closed stdout unexpectedly"
    assert line.endswith("\n")
    parsed: Any = json.loads(line)
    assert isinstance(parsed, dict)
    return parsed


def _rpc_notify(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
    proc.stdin.flush()


class TestHandleMessageProtocol:
    def test_invalid_json_returns_parse_error(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))
        response = server.handle_message("{not valid json")
        assert response is not None
        assert response["jsonrpc"] == "2.0"
        assert response["id"] is None
        assert response["error"]["code"] == JSONRPC_PARSE_ERROR

    def test_invalid_requests_return_32600(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))

        non_object = server.handle_message("[1, 2, 3]")
        assert non_object is not None
        assert non_object["error"]["code"] == JSONRPC_INVALID_REQUEST

        bad_version = server.handle_message(
            {"jsonrpc": "1.0", "id": 1, "method": "ping"}
        )
        assert bad_version is not None
        assert bad_version["id"] == 1
        assert bad_version["error"]["code"] == JSONRPC_INVALID_REQUEST

        missing_method = server.handle_message({"jsonrpc": "2.0", "id": "req-1"})
        assert missing_method is not None
        assert missing_method["id"] == "req-1"
        assert missing_method["error"]["code"] == JSONRPC_INVALID_REQUEST

        bool_id = server.handle_message({"jsonrpc": "2.0", "id": True, "method": "ping"})
        assert bool_id is not None
        assert bool_id["error"]["code"] == JSONRPC_INVALID_REQUEST

    def test_initialize_negotiates_protocol_version(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))

        res_default = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        assert res_default is not None
        assert res_default["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
        assert res_default["result"]["capabilities"] == {"tools": {"listChanged": False}}
        assert res_default["result"]["serverInfo"] == {
            "name": "aisketcher",
            "version": __version__,
        }

        res_2025 = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            }
        )
        assert res_2025 is not None
        assert res_2025["result"]["protocolVersion"] == "2025-03-26"

        res_unknown = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"},
            }
        )
        assert res_unknown is not None
        assert res_unknown["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    def test_notifications_emit_no_response(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))
        assert (
            server.handle_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
            is None
        )
        assert (
            server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 99},
                }
            )
            is None
        )

    def test_ping_and_unknown_method(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))

        ping = server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "ping"})
        assert ping == {"jsonrpc": "2.0", "id": 7, "result": {}}

        unknown = server.handle_message(
            {"jsonrpc": "2.0", "id": 8, "method": "resources/list"}
        )
        assert unknown is not None
        assert unknown["id"] == 8
        assert unknown["error"]["code"] == JSONRPC_METHOD_NOT_FOUND

    def test_tools_list_returns_all_six_tools_with_valid_schemas(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))
        response = server.handle_message(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/list"}
        )
        assert response is not None
        tools = response["result"]["tools"]
        assert len(tools) == 6
        assert {tool["name"] for tool in tools} == EXPECTED_TOOLS
        for tool in tools:
            assert isinstance(tool["description"], str) and tool["description"].strip()
            schema = tool["inputSchema"]
            assert schema["type"] == "object"
            assert isinstance(schema["properties"], dict)
            assert schema["additionalProperties"] is False
        assert tools == list_tool_definitions()

    def test_tools_call_invalid_params_and_unknown_tool(self) -> None:
        server = McpServer(McpServerConfig(default_backend="fake"))

        bad_params = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": ["not-an-object"],
            }
        )
        assert bad_params is not None
        assert bad_params["error"]["code"] == JSONRPC_INVALID_PARAMS

        missing_name = server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}}
        )
        assert missing_name is not None
        assert missing_name["error"]["code"] == JSONRPC_INVALID_PARAMS

        bad_args = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "aisketcher_list_presets", "arguments": "invalid"},
            }
        )
        assert bad_args is not None
        assert bad_args["error"]["code"] == JSONRPC_INVALID_PARAMS

        unknown_tool = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "aisketcher_nonexistent", "arguments": {}},
            }
        )
        assert unknown_tool is not None
        assert unknown_tool["error"]["code"] == JSONRPC_INVALID_PARAMS

    def test_tool_validation_errors_return_is_error_true(self, tmp_path: Path) -> None:
        sketch = _write_sketch(tmp_path / "sketch.png")
        server = McpServer(
            McpServerConfig(default_backend="fake", workspace_dir=tmp_path)
        )

        # Providing only canny_low without canny_high returns tool isError=True.
        res = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_prepare_sketch",
                    "arguments": {"image_path": str(sketch), "canny_low": 50},
                },
            }
        )
        assert res is not None
        result = res["result"]
        assert result["isError"] is True
        assert result["structuredContent"]["error"] == "ValidationError"
        assert "canny_low" in result["structuredContent"]["message"]
        assert json.loads(result["content"][0]["text"]) == result["structuredContent"]

        # Unknown argument is rejected cleanly.
        res_unknown = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_list_presets",
                    "arguments": {"bogus": True},
                },
            }
        )
        assert res_unknown is not None
        assert res_unknown["result"]["isError"] is True
        assert "Unknown argument" in res_unknown["result"]["structuredContent"]["message"]

        # Requesting MLX backend with a Canny preset fails capability check cleanly.
        res_mlx_mismatch = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": str(sketch),
                        "prompt": "paper castle",
                        "output_dir": str(tmp_path / "mlx-out"),
                        "preset": "sdxl-canny-lite@1",
                        "backend": "mlx",
                    },
                },
            }
        )
        assert res_mlx_mismatch is not None
        assert res_mlx_mismatch["result"]["isError"] is True
        assert res_mlx_mismatch["result"]["structuredContent"]["error"] in {
            "UnsupportedCapabilityError",
            "OptionalDependencyError",
        }

        # Requesting MLX backend with the MLX preset instantiates cleanly without downloading.
        mlx_studio = server._build_studio(
            preset="mlx-flux2-klein-edit@1", backend="mlx"
        )
        assert mlx_studio.backend.name == "mlx-flux2-klein"
        assert mlx_studio.preset == "mlx-flux2-klein-edit@1"


class TestWorkspaceContainmentAndTools:
    def test_workspace_containment_blocks_escapes_and_symlinks(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = _write_sketch(outside / "secret.png")

        # Relative path inside workspace works.
        inside = resolve_workspace_path(
            "subdir/out", workspace_dir=workspace, field_name="output_dir"
        )
        assert inside == (workspace / "subdir" / "out").resolve()

        # Parent traversal is rejected.
        with pytest.raises(ValidationError, match="escapes"):
            resolve_workspace_path(
                "../outside/secret.png",
                workspace_dir=workspace,
                field_name="image_path",
            )

        # Absolute path outside workspace is rejected.
        with pytest.raises(ValidationError, match="escapes"):
            resolve_workspace_path(
                secret, workspace_dir=workspace, field_name="image_path"
            )

        # Symlink inside workspace pointing outside is rejected.
        symlink_file = workspace / "sneaky.png"
        symlink_file.symlink_to(secret)
        with pytest.raises(ValidationError, match="escapes"):
            resolve_workspace_path(
                symlink_file, workspace_dir=workspace, field_name="image_path"
            )

        # Output dir passing through a symlink directory pointing outside is rejected.
        symlink_dir = workspace / "escape_dir"
        symlink_dir.symlink_to(outside)
        with pytest.raises(ValidationError, match="escapes"):
            resolve_workspace_path(
                symlink_dir / "new_study",
                workspace_dir=workspace,
                field_name="output_dir",
            )

        # Directory containing a symlinked manifest.json pointing outside is rejected.
        sneaky_dir = workspace / "sneaky_manifest_dir"
        sneaky_dir.mkdir()
        outside_manifest = outside / "manifest.json"
        outside_manifest.write_text("{}", encoding="utf-8")
        (sneaky_dir / "manifest.json").symlink_to(outside_manifest)
        server = McpServer(
            McpServerConfig(default_backend="fake", workspace_dir=workspace)
        )
        res = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_inspect_manifest",
                    "arguments": {"manifest_path": str(sneaky_dir)},
                },
            }
        )
        assert res is not None
        assert res["result"]["isError"] is True
        assert res["result"]["structuredContent"]["error"] == "ValidationError"

    def test_config_validation_and_locked_seed_overwrite(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="default_backend"):
            McpServerConfig(default_backend="unsupported")
        with pytest.raises(ValidationError, match="device"):
            McpServerConfig(device="tpu")
        with pytest.raises(ValidationError, match="workspace_dir"):
            McpServerConfig(workspace_dir=tmp_path / "does-not-exist")

        _write_sketch(tmp_path / "sketch.png")
        server = McpServer(
            McpServerConfig(default_backend="fake", workspace_dir=tmp_path)
        )
        first = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": "sketch.png",
                        "prompt": "minimalist lantern",
                        "output_dir": "locked-run",
                        "outputs": 2,
                        "seed_mode": "locked",
                        "seed": 77,
                        "max_side": 128,
                    },
                },
            }
        )
        assert first is not None
        assert first["result"]["isError"] is False
        assert first["result"]["structuredContent"]["seed_plan"] == {
            "mode": "locked",
            "seeds": [77, 77],
        }

        # Re-export without overwrite fails, then succeeds with overwrite=True.
        conflict = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": "sketch.png",
                        "prompt": "minimalist lantern",
                        "output_dir": "locked-run",
                        "outputs": 2,
                        "seed_mode": "locked",
                        "seed": 77,
                        "max_side": 128,
                    },
                },
            }
        )
        assert conflict is not None
        assert conflict["result"]["isError"] is True
        assert conflict["result"]["structuredContent"]["error"] == "ValidationError"

        replaced = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": "sketch.png",
                        "prompt": "minimalist lantern",
                        "output_dir": "locked-run",
                        "outputs": 2,
                        "seed_mode": "locked",
                        "seed": 77,
                        "max_side": 128,
                        "overwrite": True,
                    },
                },
            }
        )
        assert replaced is not None
        assert replaced["result"]["isError"] is False

        # Passing both candidate_id and candidate_index to vary is rejected.
        both = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_vary_candidate",
                    "arguments": {
                        "manifest_path": "locked-run",
                        "candidate_id": first["result"]["structuredContent"]["candidates"][0]["id"],
                        "candidate_index": 0,
                        "output_dir": "bad-vary",
                    },
                },
            }
        )
        assert both is not None
        assert both["result"]["isError"] is True
        assert both["result"]["structuredContent"]["error"] == "ValidationError"

    def test_auto_backend_uses_studio_from_preset_without_downloads(
        self, tmp_path: Path
    ) -> None:
        server = McpServer(
            McpServerConfig(
                default_preset="sdxl-canny-lite@1",
                default_backend="auto",
                cache_dir=tmp_path / "cache",
                allow_downloads=False,
            )
        )
        studio = server._build_studio(preset="sdxl-canny-lite@1", backend="auto")
        assert isinstance(studio.backend, DiffusersBackend)
        assert studio.backend.name == "diffusers"
        assert studio.preset == "sdxl-canny-lite@1"
        assert studio.preset_manager.allow_downloads is False
        assert studio.backend.local_files_only is True

    def test_run_stdio_server_ignores_blank_lines_and_formats_compact_json(self) -> None:
        stdin = io.StringIO(
            "\n"
            "   \n"
            + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            + "\n"
        )
        stdout = io.StringIO()
        exit_code = run_stdio_server(
            McpServerConfig(default_backend="fake"), stdin=stdin, stdout=stdout
        )
        assert exit_code == 0
        lines = stdout.getvalue().splitlines()
        assert len(lines) == 2
        assert ": " not in lines[0]
        assert json.loads(lines[0]) == {"jsonrpc": "2.0", "id": 1, "result": {}}
        assert len(json.loads(lines[1])["result"]["tools"]) == 6

    def test_vary_unlocked_structure_and_recipe_tamper_detection(
        self, tmp_path: Path
    ) -> None:
        _write_sketch(tmp_path / "sketch.png")
        server = McpServer(
            McpServerConfig(default_backend="fake", workspace_dir=tmp_path)
        )

        explore = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": "sketch.png",
                        "prompt": "paper castle in morning light",
                        "output_dir": "explore",
                        "seed_mode": "explicit",
                        "seeds": [11, 22],
                        "max_side": 128,
                    },
                },
            }
        )
        assert explore is not None
        assert explore["result"]["isError"] is False
        explore_data = explore["result"]["structuredContent"]
        assert len(explore_data["candidates"]) == 2
        assert explore_data["seed_plan"] == {"mode": "explicit", "seeds": [11, 22]}

        # Vary candidate by index with unlocked structure and explicit seeds.
        vary = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_vary_candidate",
                    "arguments": {
                        "manifest_path": "explore",
                        "candidate_index": 1,
                        "output_dir": "vary-unlocked",
                        "strength": "bold",
                        "lock_structure": False,
                        "seed_mode": "explicit",
                        "seeds": [101, 202],
                    },
                },
            }
        )
        assert vary is not None
        assert vary["result"]["isError"] is False
        vary_data = vary["result"]["structuredContent"]
        assert vary_data["parent_id"] == explore_data["candidates"][1]["id"]
        assert vary_data["lineage"]["locks"] == []
        assert vary_data["lineage"]["variation_strength"] == "bold"
        assert len(vary_data["candidates"]) == 2

        # Replay with export to output_dir.
        replay = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_replay_manifest",
                    "arguments": {
                        "manifest_path": vary_data["manifest_path"],
                        "output_dir": "replayed",
                        "mode": "strict",
                    },
                },
            }
        )
        assert replay is not None
        assert replay["result"]["isError"] is False
        replay_data = replay["result"]["structuredContent"]
        assert replay_data["exported_manifest_path"] is not None
        assert Path(replay_data["exported_manifest_path"]).is_file()
        assert replay_data["drift"] == []

        # Tamper recipe prompt without updating recipe_sha256: inspect flags recipe_hash_valid=False.
        manifest_file = Path(explore_data["manifest_path"])
        manifest_json = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest_json["recipe"]["prompt"] = "tampered prompt"
        manifest_file.write_text(json.dumps(manifest_json), encoding="utf-8")

        inspect = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_inspect_manifest",
                    "arguments": {"manifest_path": str(manifest_file)},
                },
            }
        )
        assert inspect is not None
        assert inspect["result"]["isError"] is False
        inspect_data = inspect["result"]["structuredContent"]
        assert inspect_data["valid"] is False
        assert inspect_data["recipe_hash_valid"] is False

        # Varying from a recipe-tampered manifest is rejected with IntegrityError.
        bad_vary = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_vary_candidate",
                    "arguments": {
                        "manifest_path": str(manifest_file),
                        "output_dir": "should-not-exist",
                    },
                },
            }
        )
        assert bad_vary is not None
        assert bad_vary["result"]["isError"] is True
        assert bad_vary["result"]["structuredContent"]["error"] == "IntegrityError"
        assert not (tmp_path / "should-not-exist").exists()


def test_mcp_device_mlx_and_quantize_4_alignment(tmp_path: Path) -> None:
    config = McpServerConfig(
        default_preset="mlx-flux2-klein-edit@1",
        default_backend="mlx",
        device="mlx",
        cache_dir=tmp_path,
    )
    server = McpServer(config)
    studio_auto = server._build_studio(
        preset="mlx-flux2-klein-edit@1", backend="auto"
    )
    studio_mlx = server._build_studio(
        preset="mlx-flux2-klein-edit@1", backend="mlx"
    )
    assert studio_auto.backend.settings.quantize == 4
    assert studio_mlx.backend.settings.quantize == 4

    with pytest.raises(ValidationError, match="device='mlx'"):
        server._build_studio(preset="flux2-klein-edit@1", backend="flux2-klein")


def test_mcp_allow_downloads_installs_via_preset_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed_presets: list[tuple[str, bool]] = []
    server = McpServer(
        McpServerConfig(
            default_preset="dreamshaper-canny@1",
            default_backend="auto",
            cache_dir=tmp_path,
            allow_downloads=True,
        )
    )

    def fake_install(preset: str, *, confirm: bool = False, **_kwargs: Any) -> Any:
        installed_presets.append((preset, confirm))
        return None

    monkeypatch.setattr(server._preset_manager, "install", fake_install)
    studio = server._build_studio(preset="dreamshaper-canny@1", backend="auto")
    assert installed_presets == [("dreamshaper-canny@1", True)]
    assert studio.backend.local_files_only is True


def test_subprocess_stdio_e2e_workflow(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_sketch = _write_sketch(outside / "outside.png")
    symlink_outside = workspace / "outside-link.png"
    symlink_outside.symlink_to(outside_sketch)

    sketch_path = _write_sketch(workspace / "sketch.png")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "aisketcher.mcp_server",
            "--backend",
            "fake",
            "--workspace-dir",
            str(workspace),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # 1. initialize -> notifications/initialized -> tools/list
        init_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["serverInfo"]["name"] == "aisketcher"
        assert init_resp["result"]["capabilities"] == {"tools": {"listChanged": False}}

        _rpc_notify(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

        list_resp = _rpc_send(
            proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        tools = list_resp["result"]["tools"]
        assert len(tools) == 6
        assert {tool["name"] for tool in tools} == EXPECTED_TOOLS

        # 2. aisketcher_list_presets
        presets_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "aisketcher_list_presets", "arguments": {}},
            },
        )
        assert presets_resp["result"]["isError"] is False
        presets_data = presets_resp["result"]["structuredContent"]
        preset_names = {entry["name"] for entry in presets_data["presets"]}
        assert "sdxl-canny-lite@1" in preset_names
        assert "flux2-klein-edit@1" in preset_names
        for entry in presets_data["presets"]:
            assert isinstance(entry["installed"], bool)
            assert isinstance(entry["download_bytes"], int)
            assert isinstance(entry["required_control"], str)
            assert isinstance(entry["steps"], int)
            assert isinstance(entry["guidance_scale"], (int, float))
            assert isinstance(entry["models"], list) and len(entry["models"]) >= 1

        # 3. aisketcher_prepare_sketch
        prep_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_prepare_sketch",
                    "arguments": {
                        "image_path": str(sketch_path),
                        "max_side": 256,
                        "canny_low": 80,
                        "canny_high": 160,
                    },
                },
            },
        )
        assert prep_resp["result"]["isError"] is False
        prep_data = prep_resp["result"]["structuredContent"]
        assert prep_data["original_size"] == [256, 192]
        assert prep_data["prepared_size"] == [256, 192]
        assert len(prep_data["source_sha256"]) == 64
        assert len(prep_data["control_sha256"]) == 64
        assert prep_data["canny"]["low"] == 80
        assert prep_data["canny"]["high"] == 160
        assert "flags" in prep_data["diagnostics"]

        # 4. aisketcher_explore_seeds (4 seeds, exports manifest)
        explore_dir = workspace / "explore-run"
        explore_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": str(sketch_path),
                        "prompt": "paper castle with warm lanterns",
                        "output_dir": str(explore_dir),
                        "outputs": 4,
                        "seed_mode": "scout",
                        "seed": 42,
                        "structure": "faithful",
                        "max_side": 128,
                    },
                },
            },
        )
        assert explore_resp["result"]["isError"] is False
        explore_data = explore_resp["result"]["structuredContent"]
        assert explore_data["study_id"].startswith("study-")
        assert explore_data["preset"] == "dreamshaper-canny@1"
        assert explore_data["backend"] == "fake"
        assert len(explore_data["recipe_sha256"]) == 64
        assert len(explore_data["candidates"]) == 4
        assert explore_data["seed_plan"]["mode"] == "scout"
        assert len(explore_data["seed_plan"]["seeds"]) == 4
        assert Path(explore_data["manifest_path"]).is_file()
        assert Path(explore_data["contact_sheet_path"]).is_file()
        for candidate in explore_data["candidates"]:
            assert Path(candidate["path"]).is_file()
            assert "structure_similarity" in candidate["scores"]

        # 5. aisketcher_inspect_manifest (verifies all hashes pass)
        inspect_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_inspect_manifest",
                    "arguments": {"manifest_path": explore_data["manifest_path"]},
                },
            },
        )
        assert inspect_resp["result"]["isError"] is False
        inspect_data = inspect_resp["result"]["structuredContent"]
        assert inspect_data["valid"] is True
        assert inspect_data["recipe_hash_valid"] is True
        assert inspect_data["schema"] == "aisketcher.manifest/v1"
        assert inspect_data["kind"] == "exploration"
        assert inspect_data["backend"] == "fake"
        assert inspect_data["preset"] == "dreamshaper-canny@1"
        assert inspect_data["recipe_sha256"] == explore_data["recipe_sha256"]
        assert len(inspect_data["verified_files"]) == 7  # source, control, contact + 4 candidates
        assert len(inspect_data["candidates"]) == 4

        # 6. aisketcher_vary_candidate (subtle, structure locked, parent lineage)
        chosen_candidate = explore_data["candidates"][2]
        vary_dir = workspace / "vary-run"
        vary_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_vary_candidate",
                    "arguments": {
                        "manifest_path": explore_data["manifest_path"],
                        "candidate_id": chosen_candidate["id"],
                        "output_dir": str(vary_dir),
                        "strength": "subtle",
                        "lock_structure": True,
                        "outputs": 4,
                    },
                },
            },
        )
        assert vary_resp["result"]["isError"] is False
        vary_data = vary_resp["result"]["structuredContent"]
        assert vary_data["parent_id"] == chosen_candidate["id"]
        assert vary_data["lineage"]["parent_id"] == chosen_candidate["id"]
        assert vary_data["lineage"]["locks"] == ["structure"]
        assert vary_data["lineage"]["variation_strength"] == "subtle"
        assert len(vary_data["candidates"]) == 4
        assert all(
            item["parent_id"] == chosen_candidate["id"]
            for item in vary_data["candidates"]
        )
        assert (vary_dir / "parent.png").is_file()

        # Verify variation manifest passes inspection too.
        vary_inspect = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_inspect_manifest",
                    "arguments": {"manifest_path": vary_data["manifest_path"]},
                },
            },
        )
        assert vary_inspect["result"]["isError"] is False
        assert vary_inspect["result"]["structuredContent"]["kind"] == "variation"
        assert (
            vary_inspect["result"]["structuredContent"]["lineage"]["parent_id"]
            == chosen_candidate["id"]
        )

        # 7. aisketcher_replay_manifest (strict mode passes)
        replay_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_replay_manifest",
                    "arguments": {
                        "manifest_path": vary_data["manifest_path"],
                        "mode": "strict",
                    },
                },
            },
        )
        assert replay_resp["result"]["isError"] is False
        replay_data = replay_resp["result"]["structuredContent"]
        assert replay_data["mode"] == "strict"
        assert replay_data["backend"] == "fake"
        assert replay_data["drift"] == []
        assert replay_data["exact_candidate_match"] is True
        assert replay_data["exported_manifest_path"] is None
        assert len(replay_data["candidates"]) == 4

        # 8. Tamper a candidate PNG -> inspect & replay return isError=True with IntegrityError
        tampered_png = Path(explore_data["candidates"][0]["path"])
        tampered_png.write_bytes(tampered_png.read_bytes() + b"tampered-bytes")

        tampered_inspect = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_inspect_manifest",
                    "arguments": {"manifest_path": explore_data["manifest_path"]},
                },
            },
        )
        assert tampered_inspect["result"]["isError"] is True
        assert (
            tampered_inspect["result"]["structuredContent"]["error"] == "IntegrityError"
        )
        assert "hash mismatch" in tampered_inspect["result"]["structuredContent"]["message"]

        tampered_replay = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_replay_manifest",
                    "arguments": {
                        "manifest_path": explore_data["manifest_path"],
                        "mode": "strict",
                    },
                },
            },
        )
        assert tampered_replay["result"]["isError"] is True
        assert (
            tampered_replay["result"]["structuredContent"]["error"] == "IntegrityError"
        )
        assert "hash mismatch" in tampered_replay["result"]["structuredContent"]["message"]

        # 9. Path traversal outside workspace_dir -> rejected with isError=True
        traversal_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_prepare_sketch",
                    "arguments": {"image_path": "../outside/outside.png"},
                },
            },
        )
        assert traversal_resp["result"]["isError"] is True
        assert traversal_resp["result"]["structuredContent"]["error"] == "ValidationError"
        assert "workspace" in traversal_resp["result"]["structuredContent"]["message"]

        symlink_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_prepare_sketch",
                    "arguments": {"image_path": str(symlink_outside)},
                },
            },
        )
        assert symlink_resp["result"]["isError"] is True
        assert symlink_resp["result"]["structuredContent"]["error"] == "ValidationError"
        assert "workspace" in symlink_resp["result"]["structuredContent"]["message"]

        output_escape_resp = _rpc_send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "aisketcher_explore_seeds",
                    "arguments": {
                        "image_path": str(sketch_path),
                        "prompt": "paper castle",
                        "output_dir": str(outside / "escaped-run"),
                    },
                },
            },
        )
        assert output_escape_resp["result"]["isError"] is True
        assert (
            output_escape_resp["result"]["structuredContent"]["error"]
            == "ValidationError"
        )
        assert not (outside / "escaped-run").exists()
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        stderr_output = proc.stderr.read() if proc.stderr is not None else ""
        returncode = proc.wait(timeout=15)
        assert returncode == 0, f"Unexpected stderr: {stderr_output}"
