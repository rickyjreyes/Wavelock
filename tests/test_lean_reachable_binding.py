"""The Lean round-1 witness of ReachableBinding.lean is the pinned solver witness (issue #51).

``Reachable.round1_witness`` and ``Reachable.round1_unique`` are kernel-checked in Lean for the
message ``Reachable.mStar``. This test checks that the bytes of that Lean literal are exactly the
witness of ``curvature_audit/artifacts/vstar_message_solver.json`` (task D), and replays the
witness through the Python reference: after block 0 is absorbed and one wave round is applied,
``v_star`` occurs at flat cell 20 (torus site (1, 4)) and nowhere else.
"""
import json
import re
from pathlib import Path

from wavelock.curvature_capacity_v1 import reference, spec
from wavelock.curvature_capacity_v1.evolve import wave_one_round
from wavelock.curvature_capacity_v1.state import initial_state

ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "lean" / "WaveLockProofs" / "ReachableBinding.lean"
SOLVER = ROOT / "curvature_audit" / "artifacts" / "vstar_message_solver.json"


def lean_mstar() -> bytes:
    src = LEAN.read_text(encoding="utf-8")
    body = re.search(r"def mStar : List Byte :=\s*(.*?)\n\n", src, re.S).group(1)
    out = bytearray()
    for part in [p.strip() for p in body.split("++")]:
        rep = re.fullmatch(r"List\.replicate (\d+) (\d+)", part)
        if rep:
            out.extend(bytes([int(rep.group(2))]) * int(rep.group(1)))
            continue
        lit = re.fullmatch(r"\[([\d,\s]+)\]", part)
        assert lit, part
        out.extend(int(v) for v in lit.group(1).split(","))
    return bytes(out)


def test_lean_witness_is_pinned_witness():
    pinned = json.loads(SOLVER.read_text(encoding="utf-8"))["task_D_round1_rate_vstar"]
    assert lean_mstar() == bytes.fromhex(pinned["witness_message_hex"])
    assert pinned["cell"] == 20 and pinned["replay_total_vstar_cells_round1"] == 1


def test_python_replay_matches_lean_statement():
    message = lean_mstar()
    padded = reference.pad(message)
    state = initial_state()
    reference._inject_block(state, reference.pack_block(padded, 0), 0, last=False)
    psi1 = wave_one_round(state.psi)
    assert [i for i, v in enumerate(psi1) if v == spec.V_STAR] == [20]
    assert 20 == 16 * 1 + 4
