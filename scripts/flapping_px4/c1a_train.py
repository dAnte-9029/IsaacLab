"""E5 train only. Use flap-train-gpu Python. No target or mixed sample tables."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from pyulog import ULog
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor

root = Path("/home/zn/flap-system-identification")
reg = root / ".worktrees/periodic-architecture-v22"
key = "velocity_rate_multistep_v1"
registry = yaml.safe_load((reg / "configs/data/velocity_rate_dataset_registry.yaml").read_text())
assert registry["default_dataset_id"] == key
spec = registry["datasets"][key]
cfg = yaml.safe_load((reg / spec["config_path"]).read_text())
assert hashlib.sha256((root / spec["manifest_path"]).read_bytes()).hexdigest() == spec["manifest_sha256"]
D = root / spec["repository_relative_root"]
s = json.loads((D / "split_manifest.json").read_text())
dates = [str(x) for x in cfg["split_dates"]["train"]]
assert s["dataset_id"] == key and dates == s["dates"]["train"]
allowed = {
    x["flight_id"]: x
    for x in s["assignments"]
    if x["split"] == "train" and x["flight_date"] in dates and x["flight_date"].startswith("2026-09")
}
assert not any(
    x["split"] != "train" and x["sha256"] in {v["sha256"] for v in allowed.values()} for x in s["assignments"]
)


def read(name, cols, ids):
    assert set(ids) <= allowed.keys()
    return pd.read_parquet(
        D / (name + "_train.parquet"), columns=["flight_id"] + cols, filters=[("flight_id", "in", list(ids))]
    )


ref = pd.read_csv(
    Path(__file__).resolve().parents[2] / "docs/audits/2026-12-22-c0/near_level.csv"
).drop_duplicates(["flight", "start_us", "end_us"])
assert len(ref) == 4
mapping = {fid[:10] + "-" + fid.split(":")[1]: fid for fid in allowed}
ids = {mapping[k] for k in ref.flight}
assert len(mapping) == len(allowed) and len(ids) == 3
native = read(
    "native_vehicle_local_position",
    "timestamp_us timestamp_sample_us z vz z_valid v_z_valid z_reset_counter vz_reset_counter heading_reset_counter ref_timestamp".split(),
    ids,
)
sample = read(
    "samples",
    "timestamp_us state_measurement_us position_ned_m_z velocity_ned_m_s_z segment_id reset_boundary gap_boundary excluded review".split(),
    ids,
)
out = Path(sys.argv[1])
out.mkdir(exist_ok=False, parents=True)
results = []
for w in ref.itertuples():
    fid = mapping[w.flight]
    entry = allowed[fid]
    path = Path(cfg["source_root"]) / entry["log_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    log = ULog(str(path), message_name_filter_list=["vehicle_local_position", "estimator_selector_status"])
    fw = log.msg_info_dict.get("ver_sw")
    print(
        w.flight,
        fw,
        log.msg_info_dict.get("ver_sw_branch"),
        [k for k in log.initial_parameters if "LINKAGE" in k or "WING_MASS" in k],
    )
    lo, hi = w.start_us, w.end_us
    for name, table in [("native", native), ("E5", sample)]:
        g = table[(table.flight_id == fid) & table.timestamp_us.between(lo - 100000, hi + 100000)]
        t = g.timestamp_us.to_numpy()
        mt = g.timestamp_sample_us.to_numpy() if name == "native" else g.state_measurement_us.to_numpy()
        if name == "native":
            h = -g.z.to_numpy()
            climb = -g.vz.to_numpy()
            assert g.z_valid.all() and g.v_z_valid.all()
            reset = max(
                g[k].nunique() - 1
                for k in ["z_reset_counter", "vz_reset_counter", "heading_reset_counter", "ref_timestamp"]
            )
            raw = log.get_dataset("vehicle_local_position").data
            j = np.searchsorted(raw["timestamp"], t)
            np.testing.assert_array_equal(raw["timestamp"][j], t)
            np.testing.assert_array_equal(raw["z"][j], -h)
            np.testing.assert_array_equal(raw["vz"][j], -climb)
            deriv = -raw["z_deriv"][j].astype(float)
            print(
                "tau",
                log.initial_parameters.get("EKF2_TAU_POS"),
                log.initial_parameters.get("EKF2_TAU_VEL"),
                [item for item in log.changed_parameters if "EKF2_TAU" in str(item)],
            )
        else:
            h = -g.position_ned_m_z.to_numpy()
            climb = -g.velocity_ned_m_s_z.to_numpy()
            reset = int(g.reset_boundary.any() or g.gap_boundary.any() or g.segment_id.nunique() > 1)
        for basis, times in [("pub", t), ("sample", mt), ("resample_20ms", mt)]:
            ts = np.r_[
                lo,
                times[(times > lo) & (times < hi)]
                if basis != "resample_20ms"
                else np.arange(lo + 20000, hi, 20000),
                hi,
            ]
            assert times[0] <= lo and times[-1] >= hi and np.min(np.diff(times)) > 0
            dh = np.diff(np.interp([lo, hi], times, h))[0]
            integral = (
                np.average(
                    (np.interp(ts, times, climb)[1:] + np.interp(ts, times, climb)[:-1]) / 2,
                    weights=np.diff(ts),
                )
                * (hi - lo)
                / 1e6
            )
            der = np.interp(ts, times, deriv)
            di = np.sum((der[1:] + der[:-1]) * np.diff(ts)) * 5e-7
            results.append(
                dict(
                    flight=w.flight,
                    date=w.date,
                    start_us=lo,
                    end_us=hi,
                    source=name,
                    time=basis,
                    dh=dh,
                    integral=integral,
                    error=integral - dh,
                    delay_ms=np.median(t - mt) / 1000,
                    max_gap_ms=np.max(np.diff(times)) / 1000,
                    reset=reset,
                    deriv_integral=di,
                    deriv_error=di - dh,
                    tau_pos=log.initial_parameters.get("EKF2_TAU_POS"),
                    tau_vel=log.initial_parameters.get("EKF2_TAU_VEL"),
                    firmware=fw,
                    tas=w.tas,
                    hz=w.frequency,
                    nose=w.pitch,
                    yaw_change=w.endpoint_yaw_deg,
                )
            )
            if basis == "pub":
                assert abs(w.endpoint_dh_m - dh) < 1e-6 and abs(w.climb * w.seconds - integral) < 1e-6
pd.DataFrame(results).to_csv(out / "obs.csv", index=False)
