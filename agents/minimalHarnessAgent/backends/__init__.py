"""Harness CLI backends, keyed by MinimalHarnessConfig.harness_backend."""

from futuresim_agents.minimalHarnessAgent.backends.claude_code import ClaudeCodeBackend
from futuresim_agents.minimalHarnessAgent.backends.codex import CodexBackend
from futuresim_agents.minimalHarnessAgent.backends.opencode import OpencodeBackend

BACKENDS = {
    b.name: b
    for b in (ClaudeCodeBackend, OpencodeBackend, CodexBackend)
}
