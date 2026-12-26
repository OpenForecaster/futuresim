__all__ = [
    "MinimalHarnessAgent",
    "MinimalHarnessConfig",
]


def __getattr__(name):
    if name == "MinimalHarnessConfig":
        from .config import MinimalHarnessConfig

        return MinimalHarnessConfig
    if name == "MinimalHarnessAgent":
        from .agent import MinimalHarnessAgent

        return MinimalHarnessAgent
    raise AttributeError(name)
