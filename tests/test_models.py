from s1.cache import Cache, request_key
from s1.models import Clairic, Clef


class FakeBackend:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def __call__(self, request: dict) -> dict:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return {"answers": {"q": {"type": "noul", "noul": 0.7}}, "usage": {"input_tokens": 10}}


class _NoThrottle:
    def after_call(self, wall_s):
        pass


NOOP = _NoThrottle()
Q = {"q": {"type": "noul", "instructions": "Is it on fire?"}}


def test_cache_hit_skips_backend(tmp_path):
    fake = FakeBackend()
    clef = Clef(cache=Cache(tmp_path), backend=fake, throttle=NOOP)
    first = clef.ask("state", Q)
    second = clef.ask("state", Q)
    assert fake.calls == 1
    assert first["_meta"]["cached"] is False and second["_meta"]["cached"] is True
    assert second["answers"] == first["answers"]


def test_key_changes_with_wording():
    a = request_key("m", "r", {"state": "queue is 10", "questions": Q})
    b = request_key("m", "r", {"state": "queue is 11", "questions": Q})
    assert a != b


def test_key_includes_revision():
    req = {"state": "s", "questions": Q}
    assert request_key("m", "rev1", req) != request_key("m", "rev2", req)


def test_error_is_recorded_not_raised(tmp_path):
    fake = FakeBackend(fail=True)
    clairic = Clairic(cache=Cache(tmp_path), backend=fake, throttle=NOOP)
    r = clairic.extract("state", {"x": {"type": "number"}})
    assert r["answers"] == {}
    assert "boom" in r["_meta"]["error"]
    clairic.extract("state", {"x": {"type": "number"}})
    assert fake.calls == 1  # the error is cached, not retried forever


def test_forget_errors_allows_retry(tmp_path):
    fake = FakeBackend(fail=True)
    clairic = Clairic(cache=Cache(tmp_path), backend=fake, throttle=NOOP)
    clairic.extract("s", {"x": {"type": "number"}})
    clairic.forget_errors(clairic.request("s", {"x": {"type": "number"}}))
    clairic.extract("s", {"x": {"type": "number"}})
    assert fake.calls == 2


def test_meta_has_wall_time(tmp_path):
    r = Clef(cache=Cache(tmp_path), backend=FakeBackend(), throttle=NOOP).ask("s", Q)
    assert r["_meta"]["wall_s"] >= 0
    assert r["_meta"]["usage"] == {"input_tokens": 10}
