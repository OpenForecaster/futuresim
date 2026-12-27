"""dsh (DeepSeek Harness) backend."""

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from futuresim_agents.minimalHarnessAgent.backends.base import BEGIN_PROMPT, HarnessBackend

logger = logging.getLogger(__name__)


class DshBackend(HarnessBackend):
    """`dsh --profile headless` answers exactly one task and has no resume
    flag. By default (dsh_persistent, prompt_mode="default") the first task
    stays open across blocking next_day calls; otherwise it is relaunched each
    day. Workspace instructions come from AGENTS.md in cwd, as for codex."""

    name = "dsh"
    exposed_files = (
        ("--ro-bind-try", "dsh_patch.json"),
        # Per-agent $DSH_HOME: profiles, sessions, credentials.
        ("--bind-try", "dsh_home"),
    )

    @property
    def returns_immediately(self) -> bool:
        return not self.config.dsh_persistent

    @property
    def stdout_path(self) -> Path:
        return self.internal_dir / "dsh_stdout.log"

    def home(self) -> Path:
        """Per-agent $DSH_HOME under the agent dir.

        Keeping it out of the shared ~/.dsh means parallel agents never contend
        for the same profile directory, and the headless profile template
        auto-initializes offline (it only symlinks packages out of the install
        tree). Created on the host so the bind exists and the state survives
        across days.
        """
        home = self.internal_dir / "dsh_home"
        home.mkdir(parents=True, exist_ok=True)
        return home

    def dsh_bin(self) -> str:
        return os.path.realpath(shutil.which(self.config.dsh_path) or self.config.dsh_path)

    def node_bin(self) -> str:
        """Resolve the node interpreter dsh runs under, failing loudly if old.

        dsh is written against modern node (optional chaining, undici fetch).
        The Condor execute nodes carry a node 12 on PATH, under which dsh dies
        with a bare SyntaxError repeated once per simulation day and the run
        silently scores zeros — so check the version at spawn time instead.
        """
        node_bin = os.path.realpath(
            self.config.dsh_node_path or shutil.which("node") or "node"
        )
        version = subprocess.run(
            [node_bin, "-v"], capture_output=True, text=True
        ).stdout.strip()
        major = int(version.lstrip("v").split(".")[0] or 0)
        if major < 20:
            raise RuntimeError(
                f"dsh needs node >= 20, but {node_bin} is {version}. "
                "Set dsh_node_path in the agent config."
            )
        return node_bin

    def write_patch(self) -> Path:
        """Write the `--patch` overlay that turns stock dsh into our harness.

        Four id-targeted overrides plus one insert, applied on top of the
        headless profile:
          - llm-pi-ai / agent-default-model: point the model route at the
            configured gateway (OpenRouter). With dsh_base_url empty we
            instead select dsh's first-party `deepseek-official` adapter.
          - tool-web: drop `web_search`/`web_fetch`. Forecast sims must
            retrieve only through the date-capped MCP `search_news` tool.
          - insert mcp-forecast: our MCP server, whose tools dsh registers as
            `mcp__forecast__*` — the same names Claude Code and codex produce,
            so prompt.py needs no backend-specific text.

        Emitted as JSON, which dsh's YAML loader accepts verbatim; nothing
        here needs the `!!js` expression syntax a hand-written YAML would.
        """
        mcp_cmd, mcp_args = self.agent._build_mcp_invocation()
        effort = self.config.dsh_reasoning_effort

        if self.config.dsh_base_url:
            provider = "fsim_gateway"
            patch: List[Dict[str, Any]] = [{
                "id": "llm-pi-ai",
                "config": {
                    "providers": {
                        provider: {
                            "displayName": "fsim_gateway",
                            "apiKeyEnv": self.config.dsh_api_key_env,
                            # pi-ai ships no route under this key, so the
                            # profile declares the whole provider.
                            "api": "openai-completions",
                            "baseURL": self.config.dsh_base_url,
                            # The endpoint URL is not one pi-ai recognizes, so
                            # name the reasoning dialect explicitly.
                            "compat": {"thinkingFormat": self.config.dsh_thinking_format},
                            # Route-level default effort. Omitted when unset so
                            # the request carries no reasoning field at all.
                            **({"reasoning": effort} if effort else {}),
                            "models": [{
                                "id": self.config.model,
                                "name": self.config.model,
                                "contextWindow": 1000000,
                                # pi-ai defaults a hand-declared model to
                                # non-reasoning, and a non-reasoning model
                                # silently drops the route default. Declaring
                                # the level (key = level, value = wire
                                # spelling) is what makes it dispatchable.
                                **({"reasoningEfforts": {effort: effort}} if effort else {}),
                            }],
                        },
                    },
                },
            }]
        else:
            provider = "deepseek-official"
            patch = [{
                "id": "llm-deepseek",
                "config": {"apiKeyEnv": self.config.dsh_api_key_env},
            }]

        patch.extend([
            {
                "id": "agent-default-model",
                "config": {"provider": provider, "model": self.config.model},
            },
            {"id": "tool-web", "config": {"search": False, "fetch": False}},
            {"insert": [{
                "id": "mcp-forecast",
                "name": "@deepseek-ai/dsh-mcp-client",
                "config": {
                    "serverName": "forecast",
                    "transport": "stdio",
                    "command": mcp_cmd,
                    "args": mcp_args,
                    # next_day blocks until the driver advances the day, and
                    # search_news can take a while; the 60s default is far
                    # too tight for both.
                    "toolCallTimeoutMs": 3_600_000,
                    # A day that silently loses its only retrieval and
                    # submission path is worse than a day that fails loudly.
                    "failOnStartupError": True,
                },
            }]},
        ])

        path = self.internal_dir / "dsh_patch.json"
        path.write_text(json.dumps(patch, indent=2))
        return path

    def start(self) -> None:
        patch_path = self.write_patch()
        self.write_agents_md()
        prompt = self.day_advanced_prompt() if self.agent._started else BEGIN_PROMPT
        # dsh is an npm tree, not a self-contained binary: invoke it through an
        # explicit modern node so the sandbox doesn't have to preserve PATH
        # (the system /usr/bin/node here is v12, far below what dsh needs).
        cmd = [
            self.node_bin(), self.dsh_bin(),
            "--profile", "headless",
            "--patch", self.agent._sandbox_path(patch_path),
            *self.config.extra_flags,
            prompt,
        ]
        env = os.environ.copy()
        env["DSH_HOME"] = self.agent._sandbox_path(self.home())
        # dsh_api_key wins so a direct-provider route (z.ai, DeepSeek) is not
        # silently handed the OpenRouter key that happens to be in scope.
        api_key = self.config.dsh_api_key or self.config.openrouter_api_key
        if api_key:
            env[self.config.dsh_api_key_env] = api_key
        if self.config.network_isolation:
            env.update(self.agent._egress_env_overrides())
            # node's global fetch ignores *_PROXY by default; this opt-in is
            # what routes dsh's provider calls through the egress bridge.
            env["NODE_USE_ENV_PROXY"] = "1"
        self.launch(cmd, env)

    def install_binds(self):
        # ~/.local/bin/dsh resolves through the .bin shim to
        # <install>/node_modules/@deepseek-ai/dsh/lib/bin.js; cut at
        # node_modules so the whole dependency graph resolves. dsh ships no
        # runtime, so the node install goes in too. ~/.dsh is never exposed.
        args = []
        install = self.dsh_bin().split("/node_modules/")[0]
        if os.path.exists(install):
            args.extend(["--ro-bind", install, install])
        node_install = os.path.dirname(os.path.dirname(os.path.realpath(self.node_bin())))
        args.extend(["--ro-bind", node_install, node_install])
        return args
