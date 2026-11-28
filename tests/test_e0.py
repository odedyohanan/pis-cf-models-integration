import s1  # noqa: F401
from s1.probe import (clairic_readback_fields, clef_known_questions, clef_p_true, clef_prediction,
                      clef_truth, readback_correct, readback_truth)
from test_render import history, tel, pol


def test_truth_most_cores():
    assert clef_truth(history())["most_cores"] == "B"  # B uses 3.33 cores in the fixture


def test_truth_slo_and_level():
    h = [(tel(p99=4.0), pol()), (tel(p99=14.2), pol())]
    t = clef_truth(h)
    assert t["slo_now"] is True and t["p99_level"] == 2


def test_truth_queue_growing():
    assert clef_truth(history())["queue_growing"] is True


def test_readback_truth_uses_rendered_rounding():
    t = readback_truth(history())
    assert t["b_rate"] == 833 and t["a_p99_ms"] == 11
    assert t["p99_change"] == 7


def test_readback_tolerance():
    assert readback_correct("b_rate", 833.4, 833) is True
    assert readback_correct("b_rate", 850, 833) is False
    assert readback_correct("a_p99_ms", None, 4.0) is False
    assert readback_correct("a_p99_ms", 4.0, None) is None


def test_clef_answer_helpers():
    ans = {"type": "score", "score": 1.8, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.6, "3": 0.1}}
    assert clef_prediction("p99_level", ans) == 2
    assert clef_p_true(ans, 2) == 0.6
    assert clef_p_true({"type": "noul", "noul": 0.8}, False) == 0.2 or abs(
        clef_p_true({"type": "noul", "noul": 0.8}, False) - 0.2) < 1e-12


def test_builders_have_types():
    assert all("type" in f for f in clairic_readback_fields().values())
    assert set(clef_known_questions()) == {"slo_now", "queue_growing", "most_cores", "p99_level"}
