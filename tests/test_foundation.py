"""The copied foundation: imports, checkpoints, the default simulator and one R6 episode."""
import hashlib
import json
from pathlib import Path

import s1  # noqa: F401  (puts foundation/ on sys.path)
from pis import adapters
from pis.config import resolve, sibling_paths
from pis.fastsim import FastSimulator
from pis.harness import BaseGreedyController, run_scenario, scenario_metrics
from pis.phase_b.scenarios import DegradedSim, scenario_for
from sim.simulator import Simulator

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints"
R6_SHA = "ca02c87cf70d40a735b698cb5561c20b2816864349de33bf04d6824c0c2247fd"
GRU_SHA = "aa1dea80d94832e4f9247d0c34def2c9a8579fb93d9103f82813f3c9f55c1852"   # prefix in the foundation's reports


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_r6_episode_runs():
    spec = adapters.make_spec(1100)
    recs = run_scenario(1100, BaseGreedyController(spec), 60.0)
    m = scenario_metrics(recs, spec)
    assert len(recs) == 120 and m["windows"] == 120
    assert m["value_per_s"] > 0


def test_checkpoint_hashes():
    assert _sha(CKPT / "rl_r6.pt") == R6_SHA
    assert _sha(CKPT / "gru_mix_bounded.pt") == GRU_SHA
    for i in range(1, 5):
        recipe = json.loads((CKPT / f"ens_{i}.recipe.json").read_text())
        assert _sha(CKPT / f"ens_{i}.pt") == recipe["sha256"]


def test_paths_resolve_into_this_repo():
    assert sibling_paths()["sched"] == ROOT / "foundation"
    assert sibling_paths()["worldmodel"] == ROOT / "foundation"
    assert resolve("sched:models/rl_r6/final.pt") == CKPT / "rl_r6.pt"
    assert resolve("worldmodel:models/gru_mix_bounded.pt") == CKPT / "gru_mix_bounded.pt"
    assert resolve("models/ens_3.pt") == CKPT / "ens_3.pt"
    step_a = json.loads((ROOT / "foundation" / "configs" / "step_a.json").read_text())
    assert all(resolve(m).is_file() for m in step_a["members"])


def test_fast_is_default(monkeypatch):
    monkeypatch.delenv("S1_PYTHON_SIM", raising=False)
    assert adapters.simulator_class() is FastSimulator
    assert type(adapters.make_sim(1100, 1.0)) is FastSimulator
    assert type(adapters.clone_sim(adapters.make_sim(1100, 1.0), reseed=3)) is FastSimulator
    assert type(DegradedSim(scenario_for(3100)).sim) is FastSimulator
    monkeypatch.setenv("S1_PYTHON_SIM", "1")
    assert adapters.simulator_class() is Simulator
    assert type(adapters.make_sim(1100, 1.0)) is Simulator
