import numpy as np

import s1  # noqa: F401
from s1.clairic_tasks import STEPS, TARGETS, clairic_state, field_name, forecast_fields, parse_forecast
from test_render import KNOWN, history, pol


class FakeState:
    def __init__(self):
        self.history, self.known, self.current = history(), KNOWN, pol()
        self.candidates = [pol(a_share=55), pol()]


def test_forecast_fields_have_bounds():
    f = forecast_fields()
    assert len(f) == len(TARGETS) * len(STEPS)
    for spec in f.values():
        assert spec["type"] == "estimate" and spec["min"] < spec["max"]
        if spec["scale"] == "log":
            assert spec["min"] > 0


def test_parse_forecast_shapes():
    ans = {field_name("a_p99_ms", 1): {"median": 5.0, "p10": 3.0, "p90": 9.0},
           field_name("a_p99_ms", 3): {"median": 6.0, "p10": 4.0, "p90": 12.0}}
    p = parse_forecast(ans, "a_p99_ms")
    assert p["median"][:2].tolist() == [5.0, 6.0] and np.isnan(p["median"][2])


def test_clairic_state_mentions_candidate():
    s = FakeState()
    assert "A share 40 -> 55" in clairic_state(s, 0)
    assert "no change" in clairic_state(s, 1)
    assert "Next policy" not in clairic_state(s, None)
