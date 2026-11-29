from s1.cache import Cache
from s1.gpu_guard import Throttle, thermal_status
from s1.models import Clef

COOL = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded"""
HOT = """CPU Power notify
	CPU_Scheduler_Limit 	= 100
	CPU_Available_CPUs 	= 11
	CPU_Speed_Limit 	= 70"""


def test_thermal_status_cool_and_hot():
    assert thermal_status(COOL)["hot"] is False
    assert thermal_status(HOT)["hot"] is True
    assert thermal_status(HOT.replace("= 70", "= 100"))["hot"] is False


def test_pause_is_ratio_of_call_time():
    slept = []
    t = Throttle(pause_ratio=1.0, sleep=slept.append, status=lambda: {"hot": False}, log=lambda m: None)
    t.after_call(2.5)
    assert slept == [2.5]


def test_heat_guard_rests_until_cool():
    slept, states = [], iter([{"hot": True, "raw": "x"}, {"hot": True, "raw": "x"}, {"hot": False}])
    t = Throttle(pause_ratio=0.0, cooldown_s=60, check_every=1, sleep=slept.append,
                 status=lambda: next(states), log=lambda m: None)
    t.after_call(1.0)
    assert slept == [60, 60] and t.cooldowns == 2


def test_cached_hit_is_not_throttled(tmp_path):
    calls = []
    t = Throttle(pause_ratio=1.0, sleep=calls.append, status=lambda: {"hot": False}, log=lambda m: None)
    clef = Clef(cache=Cache(tmp_path), backend=lambda r: {"answers": {}}, throttle=t)
    clef.ask("s", {"q": {"type": "noul"}})
    clef.ask("s", {"q": {"type": "noul"}})
    assert len(calls) == 1
