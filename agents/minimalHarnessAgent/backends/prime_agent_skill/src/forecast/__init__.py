import os

from rlm import McpIntegration


class Forecast(McpIntegration):
    server = "forecast"
    url = os.environ["FORECAST_MCP_URL"]
    bearer_token_env = "FORECAST_MCP_TOKEN"


_client = Forecast()


async def submit_forecasts(question_id, outcomes):
    """Submit one forecast, raising if the server rejected it.

    The MCP tool reports rejections — too many outcomes, probabilities summing
    past 1, an unknown qid — as an ordinary return string. Wrapping the bare
    call in try/except therefore counts a rejection as a success and the
    forecast silently never persists, so raise instead.
    """
    result = await _client.submit_forecasts(
        question_id=str(question_id), outcomes=outcomes
    )
    if isinstance(result, str) and result.lstrip().startswith("Error"):
        raise ValueError(result)
    return result


# Forward bare module access to the instance, except the names the
# kernel bootstrap probes — forwarding `run` would make it treat the
# module as a callable skill and break tool dispatch.
_RESERVED = {"run", "__wrapped__", "__call__"}


def __getattr__(name):
    if name.startswith("_") or name in _RESERVED:
        raise AttributeError(name)
    return getattr(_client, name)
