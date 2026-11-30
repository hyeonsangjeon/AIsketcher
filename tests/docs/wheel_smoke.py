"""Smoke-test the installed wheel without importing the repository examples."""

from __future__ import annotations

import sys
import tempfile
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import aisketcher
from aisketcher.cli import main
from aisketcher.studio_app import AppController, GuidedSampleCatalog, build_app


def run() -> None:
    assert version("AIsketcher") == aisketcher.__version__ == "0.5.0"
    assert find_spec("AIsketcher") is None
    assert find_spec("aisketcher.modelPipe") is None

    # Verify MlxFluxBackend remains lazy and does not import mlx/mflux at import or init time.
    assert "mlx" not in sys.modules
    assert "mflux" not in sys.modules
    mlx_backend = aisketcher.MlxFluxBackend()
    assert mlx_backend.name == "mlx-flux2-klein"
    assert mlx_backend.capabilities.controls == ("reference-image",)
    assert mlx_backend.capabilities.supports_seed is True
    assert "mlx" not in sys.modules
    assert "mflux" not in sys.modules

    # Verify MCP server initialize handshake and tool catalog exposure.
    mcp_server = aisketcher.McpServer()
    init_response = mcp_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init_response is not None
    assert init_response["result"]["protocolVersion"] == "2024-11-05"
    assert init_response["result"]["serverInfo"]["name"] == "aisketcher"
    assert init_response["result"]["serverInfo"]["version"] == "0.5.0"
    tools_response = mcp_server.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    assert tools_response is not None
    tools = tools_response["result"]["tools"]
    assert len(tools) == 6
    assert {tool["name"] for tool in tools} == {
        "aisketcher_list_presets",
        "aisketcher_prepare_sketch",
        "aisketcher_explore_seeds",
        "aisketcher_vary_candidate",
        "aisketcher_inspect_manifest",
        "aisketcher_replay_manifest",
    }

    sample = GuidedSampleCatalog().load()
    assert len(sample.candidates) == 4
    assert sample.manifest_path.is_file()

    with tempfile.TemporaryDirectory(prefix="aisketcher-wheel-smoke-") as temporary:
        root = Path(temporary)
        config = root / "aisketcher.yaml"
        assert (
            main(
                [
                    "init",
                    "--path",
                    str(config),
                    "--outputs",
                    "1",
                    "--seed-mode",
                    "locked",
                    "--seed",
                    "6764547109648557242",
                    "--offline",
                ]
            )
            == 0
        )
        assert config.is_file()
        controller = AppController(workspace_root=root / "workspace")
        app = build_app(controller)
        assert app._studio_launch_kwargs["server_name"] == "127.0.0.1"
        assert controller.guided.available is True
        close = getattr(app, "close", None)
        if callable(close):
            close()

    print("installed wheel, CLI, Studio, and Guided Sample smoke test passed")


if __name__ == "__main__":
    run()
