"""Harness CLI backends, keyed by MinimalHarnessConfig.harness_backend."""

from futuresim_agents.minimalHarnessAgent.backends.agy import AgyBackend
from futuresim_agents.minimalHarnessAgent.backends.claude_code import ClaudeCodeBackend
from futuresim_agents.minimalHarnessAgent.backends.codex import CodexBackend
from futuresim_agents.minimalHarnessAgent.backends.dsh import DshBackend
from futuresim_agents.minimalHarnessAgent.backends.muse import MuseBackend
from futuresim_agents.minimalHarnessAgent.backends.opencode import OpencodeBackend
from futuresim_agents.minimalHarnessAgent.backends.prime_agent import PrimeAgentBackend

BACKENDS = {
    b.name: b
    for b in (ClaudeCodeBackend, OpencodeBackend, CodexBackend, PrimeAgentBackend,
              DshBackend, MuseBackend, AgyBackend)
}
