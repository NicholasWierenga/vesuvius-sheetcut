"""Recount the saved post-hoc cost sample without running the benchmark."""
import csv
import json
from pathlib import Path
from statistics import median

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def test_profile_records():
    plan = json.loads((EVIDENCE/"plan.json").read_text())
    blocks = ["-".join(map(str, c["index"])) for c in plan[:5]]
    with (EVIDENCE/"profile.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_case = {(r["method"], r["block"]): r for r in rows}
    expected = {  # median wall seconds, CPU seconds, peak MiB, largest peak MiB
        "raw": (0.039, 0.031, 91.5, 91.6),
        "erosion": (1.389, 1.078, 188.7, 188.9),
        "cut": (3.688, 2.891, 210.9, 246.4),
        "flood_cut": (0.143, 0.109, 119.7, 119.8),
        "compete_cut": (0.876, 0.812, 266.8, 267.5),
    }
    assert len(rows) == 25 == len(by_case)
    assert set(by_case) == {(m, b) for m in expected for b in blocks}
    for row in rows:
        assert row["verified"] == "True"
        assert float(row["peak_mib"]) - float(row["pre_peak_mib"]) == float(row["peak_rise_mib"])
        if row["method"] == "cut":
            assert 0 < float(row["propose_s"]) <= float(row["compute_s"])

    def values(method, key):
        return [float(by_case[method, b][key]) for b in blocks]

    for method, target in expected.items():
        peaks = values(method, "peak_mib")
        assert (round(median(values(method, "compute_s")), 3),
                round(median(values(method, "cpu_s")), 3),
                round(median(peaks), 1), round(max(peaks), 1)) == target

    for method, baseline, seconds, mib in (("cut", "raw", 3.657, 119.4),
                                           ("cut", "erosion", 2.849, 22.0),
                                           ("compete_cut", "flood_cut", 0.733, 147.2)):
        for key, target, places in (("compute_s", seconds, 3), ("peak_mib", mib, 1)):
            a, b = values(method, key), values(baseline, key)
            assert round(median(x-y for x, y in zip(a, b)), places) == target
