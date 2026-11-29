import numpy as np

import s1  # noqa: F401
from s1.features import CLAIRIC_NAMES, CLEF_NAMES, RAW_NAMES, model_features, raw_features
from test_render import history


def test_feature_lengths_match_names():
    assert len(raw_features(history())) == len(RAW_NAMES)
    assert len(model_features(None, None)) == len(CLAIRIC_NAMES) + len(CLEF_NAMES)


def test_missing_answer_gives_nan():
    assert np.isnan(model_features(None, None)).all()


def test_model_features_read_answers():
    ans = {"p99_10s": {"median": 12.0}, "trend": {"value": "rising"}}
    f = model_features(ans, {"p_trouble_now": 0.9})
    assert f[0] == 12.0 and f[3] == 1.0 and f[4] == 0.0 and f[5] == 0.9


def test_raw_deltas():
    f = raw_features(history())
    assert f[RAW_NAMES.index("d4_queue_len")] == 80  # queue rose 20 per window in the fixture
