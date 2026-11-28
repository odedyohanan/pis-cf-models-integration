import json

import s1  # noqa: F401
from s1.render import RENDERERS, render_diff, render_json, render_policy, render_words

HOME = "/" + "Users" + "/"


def tel(p99=4.0, queue=2, t=1.5):
    return {"t": t, "window_s": 0.5,
            "a": {"arrivals": 1307, "rate": 2614.0, "p50_ms": 0.99999, "p99_ms": p99, "p99_valid": True,
                  "completions": 1306, "completed_ontime": 1306, "late_new": 0, "queue_overdue": 0,
                  "queue_oldest_age_ms": 2.9999, "queue_len": queue, "queue_work_ms": 2.70307,
                  "cpu_cores": 1.9057},
            "b": {"batches": 416.666, "rate": 833.333, "buffer": 0.0, "cpu_cores": 3.3333},
            "c": {"work_core_ms": 333.333, "cpu_cores": 0.66667},
            "cpu_util": [0.476] * 4 + [1.0] * 4,
            "cpu_usage_by_workload": [[0.476] * 4 + [0.0] * 4, [0.0] * 4 + [0.833] * 4, [0.0] * 4 + [0.167] * 4],
            "gpu_temp": [54.24, 52.34], "gpu_power": [1.0, 0.667]}


def pol(a_cpus=(0, 1, 2, 3), a_share=40, b_cpus=(4, 5, 6, 7), gpus_b=(0, 1)):
    return {"version": 1, "valid_for_ms": 500, "workloads": {
        "A": {"preferred_cpus": list(a_cpus), "cpu_share": a_share, "latency_class": "critical", "gpus": []},
        "B": {"preferred_cpus": list(b_cpus), "cpu_share": 50, "latency_class": "batch", "gpus": list(gpus_b)},
        "C": {"preferred_cpus": [4, 5, 6, 7], "cpu_share": 10, "latency_class": "best_effort", "gpus": []}}}


KNOWN = {"a_service_ms": 0.7, "interference": 0.3, "room_temp": 25.0}


def history(n=8):
    return [(tel(p99=4.0 + i, queue=2 + 20 * i, t=0.5 * (i + 1)), pol()) for i in range(n)]


def test_json_contains_latest_p99():
    out = render_json(history(), KNOWN)
    data = json.loads(out)
    assert data["windows"][-1]["A"]["p99_ms"] == 11.0


def test_json_rounds_values():
    out = render_json(history(1), KNOWN)
    assert "0.99999" not in out and '"p50_ms":1,' in out


def test_words_mentions_slo():
    out = render_words(history(), KNOWN)
    assert "SLO" in out and "10 ms" in out


def test_words_mentions_queue_trend():
    out = render_words(history(), KNOWN)
    assert "rose" in out


def test_diff_no_change():
    assert render_diff(pol(), pol()) == "no change"


def test_diff_cpu_move():
    cur = pol(a_cpus=(0, 1, 2), b_cpus=(3, 4, 5, 6, 7))
    new = pol(a_cpus=(0, 1, 2, 3), b_cpus=(4, 5, 6, 7))
    out = render_diff(cur, new)
    assert "A CPUs 0,1,2 -> 0,1,2,3" in out and "B CPUs 3,4,5,6,7 -> 4,5,6,7" in out


def test_diff_share_and_gpu():
    out = render_diff(pol(), pol(a_share=55, gpus_b=(1,)))
    assert "A share 40 -> 55" in out
    assert "B GPUs 0,1 -> 1" in out


def test_policy_in_words():
    out = render_policy(pol())
    assert "A: CPUs 0,1,2,3" in out and "share 40" in out


def test_budget_truncates_oldest_first():
    for name, fn in RENDERERS.items():
        out = fn(history(8), KNOWN, max_chars=1500)
        assert len(out) <= 1500, name
        assert "truncated" in out, name
        assert "11" in out, name  # the newest window survives


def test_no_absolute_paths_in_output():
    for fn in RENDERERS.values():
        assert HOME not in fn(history(), KNOWN)


def test_words_name_each_gpu():
    out = render_words(history(1), KNOWN)
    assert "GPU 0 at 54.2 C" in out and "GPU 1 at 52.3 C" in out


def test_window_times_keep_half_seconds():
    h = [(tel(t=206.0), pol()), (tel(t=206.5), pol())]
    assert "At t=206.0 s" in render_words(h, KNOWN) and "At t=206.5 s" in render_words(h, KNOWN)
    assert '"t_s":206.5' in render_json(h, KNOWN)


def test_empty_cpu_list_means_any():
    p = pol(a_cpus=())
    assert "A: CPUs any" in render_policy(p)
    assert "A CPUs any -> 0,1,2,3" in render_diff(p, pol())
