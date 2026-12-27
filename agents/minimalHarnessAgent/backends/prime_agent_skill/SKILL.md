---
name: forecast
description: The forecasting simulation tools — news search, forecast submission, and advancing the day. Required for every action in this simulation; there is no other way to search or submit.
---

# forecast

```python
import forecast

# Discover the exact tool names and argument schemas first.
for t in await forecast.list_tools():
    print(t["name"], "-", t["description"])
```

Every tool is async — always `await`. Results come back as parsed
Python objects, so do not `json.loads` them.

`submit_forecasts` raises `ValueError` when the server rejects a
forecast (most often more than {max_outcomes} outcomes, or probabilities
summing above 1). A rejected forecast is NOT recorded, so never
swallow that exception — fix the distribution and resubmit, and
count the successes so you can tell how many actually landed.

Call `await forecast.next_day()` once you are done with the current
day; the simulator advances after this session exits.
