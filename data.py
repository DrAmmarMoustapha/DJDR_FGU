"""OULAD audit, historical splits and time-limited event reconstruction."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import itertools
import numpy as np
import pandas as pd

TABLES = "studentRegistration studentInfo courses studentVle vle studentAssessment assessments".split()
K = ["code_module", "code_presentation", "id_student"]
DEM = ["gender", "age_band", "disability", "imd_band", "highest_education", "region"]
DAYS = (28, 56, 84)
ROLES = (
    "predictor",
    "calibration",
    "selection",
    "threshold",
    "scheduler",
    "validation",
    "test",
)
REGIMES = ["independent", "common", "mixed"]
S = [s for j in range(6) for s in itertools.combinations(range(5), j)]
M = np.array([[i in s for i in range(5)] for s in S], bool)
A = np.array([[set(t) <= set(s) for t in S[1:]] for s in S], float)
ORDER = M.sum(1)[1:]
INV = np.linalg.inv(A[1:])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(out, name, obj):
    p = out / name
    temp = p.with_suffix(".temp")
    temp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        ),
        encoding="utf8",
    )
    temp.replace(p)


def read(path, cols):
    d = pd.read_csv(path, na_values=["?"], usecols=cols)
    for col in set(cols) & {
        "date_registration",
        "date_unregistration",
        "date_submitted",
        "module_presentation_length",
        "num_of_prev_attempts",
        "studied_credits",
        "is_banked",
        "id_assessment",
        "id_student",
        "id_site",
    }:
        d[col] = pd.to_numeric(d[col], errors="raise")
        z = d[col].dropna()
        check(np.isfinite(z).all() and (z % 1 == 0).all(), f"Invalid integer: {col}")
    required = [
        c for c in cols if c not in DEM + ["date_registration", "date_unregistration"]
    ]
    check(
        not d[required].isna().any().any(), f"Missing key, feature or outcome in {path}"
    )
    return d


def roster(folder, out, seed, cohort="2014J"):
    r = read(
        folder / "studentRegistration.csv",
        K + ["date_registration", "date_unregistration"],
    )
    i = read(
        folder / "studentInfo.csv",
        K + DEM + ["final_result", "num_of_prev_attempts", "studied_credits"],
    )
    courses = read(folder / "courses.csv", K[:2] + ["module_presentation_length"])
    r = r.merge(i, how="outer", on=K, validate="1:1", indicator=True)
    check(r._merge.eq("both").all(), "Unmatched registration and information keys")
    r = r.drop(columns="_merge").merge(courses, how="left", on=K[:2], validate="m:1")
    check(
        r.module_presentation_length.notna().all()
        and r.final_result.isin(["Distinction", "Pass", "Fail", "Withdrawn"]).all(),
        "Missing course or unexpected outcome",
    )
    check(
        r.code_module.isin([s * 3 for s in "ABCDEFG"]).all(),
        "Expected OULAD modules AAA through GGG",
    )
    u = r.date_unregistration
    bad = pd.DataFrame(
        dict(
            missing_registration=r.date_registration.isna(),
            inconsistent=r.final_result.eq("Withdrawn") != u.notna(),
            invalid_time=(u < r.date_registration)
            | (u > r.module_presentation_length)
            | (r.date_registration > r.module_presentation_length),
        )
    )
    audit = dict(
        raw=len(r),
        missing_unregistration=u.isna().sum(),
        flags=bad.sum().to_dict(),
        quarantined=bad.any(axis=1).sum(),
    )
    test = r.code_presentation.eq(cohort)
    # Secondary protocol is temporally earlier and reserves both sets of test identities.
    reserve = r.code_presentation.eq("2014J")
    audit["cohort"] = cohort
    audit["other_test_overlap_removed"] = 0
    if cohort == "2014B":
        both = test & r.id_student.isin(r.loc[reserve, "id_student"])
        audit["other_test_overlap_removed"] = int((both & ~bad.any(axis=1)).sum())
        test = test & ~both
    # Reserve every official test identity, including excluded registrations.
    hist = r.code_presentation.isin(
        ["2013B", "2013J"] if cohort == "2014J" else ["2013B"]
    )
    shared = hist & r.id_student.isin(r.loc[test | reserve, "id_student"])
    check(
        (r.loc[hist, "module_presentation_length"] < 335).all(),
        "Historical outcome horizon too long",
    )
    audit.update(
        excluded_nonprotocol_valid=int(
            (~bad.any(axis=1) & ~(hist | r.code_presentation.eq(cohort))).sum()
        ),
        excluded_shared_valid=int((shared & ~bad.any(axis=1)).sum()),
    )
    r = (
        r.loc[~bad.any(axis=1) & (test | (hist & ~shared))]
        .sort_values(K)
        .reset_index(drop=True)
    )
    r["row"] = np.arange(len(r))
    ids = np.random.default_rng(seed).permutation(
        sorted(r.loc[r.code_presentation.ne(cohort), "id_student"].unique())
    )
    lookup = {
        int(v): role
        for role, group in zip(
            ROLES[:-1],
            np.split(
                ids, (np.array([0.4, 0.5, 0.55, 0.60, 0.85]) * len(ids)).astype(int)
            ),
        )
        for v in group
    }
    r["role"] = r.id_student.map(lookup).fillna("test")
    check(
        r.role.eq("test").equals(r.code_presentation.eq(cohort))
        and r.groupby("id_student").role.nunique().max() == 1,
        "Role overlap",
    )
    r["student"] = pd.factorize(r.id_student)[0]
    audit["roles"] = r.groupby("role").size().to_dict()
    audit["unique_students"] = r.groupby("role").student.nunique().to_dict()
    audit["held_out_modules"] = sorted(
        set(r.loc[r.role.eq("test"), "code_module"])
        - set(r.loc[r.role.ne("test"), "code_module"])
    )
    write(out, "audit.json", audit)
    r[["row", "student", "role"] + K[:2]].to_csv(out / "split_local.csv", index=False)
    return r, audit


def events(folder, r, audit, chunksize):
    # Keep days 0..84. Repeated daily aggregates are summed, never blindly dropped.
    site = K[:2] + ["id_site"]
    v = read(folder / "vle.csv", site + ["activity_type"])
    v["feed"] = (
        v.activity_type.map({"forumng": 0, "oucontent": 1, "resource": 2, "url": 2})
        .fillna(3)
        .astype(int)
    )
    daily = np.zeros((len(r), 5, 85), dtype=np.int64)
    raw = used = total = 0
    lookup = r[K + ["row"]]
    for c in pd.read_csv(
        folder / "studentVle.csv",
        na_values=["?"],
        chunksize=chunksize,
        usecols=K + ["date", "id_site", "sum_click"],
    ):
        raw += len(c)
        check(
            not c.isna().any().any()
            and (c.sum_click >= 0).all()
            and np.isfinite(c[["date", "sum_click"]]).all().all()
            and (c[["date", "sum_click"]] % 1 == 0).all().all(),
            "Invalid event",
        )
        c = (
            c.loc[c.date.between(0, 84)]
            .merge(lookup, on=K, validate="m:1")
            .merge(v[site + ["feed"]], on=site, validate="m:1", how="left")
        )
        check(c.feed.notna().all(), "Unknown VLE site in eligible events")
        np.add.at(
            daily,
            (c.row.to_numpy(int), c.feed.to_numpy(int), c.date.to_numpy(int)),
            c.sum_click.to_numpy(np.int64),
        )
        used += len(c)
        total += int(c.sum_click.sum())
    check(daily.sum() == total, "Click conservation failed")
    e = read(
        folder / "studentAssessment.csv",
        ["id_assessment", "id_student", "date_submitted", "is_banked"],
    )
    a = read(folder / "assessments.csv", K[:2] + ["id_assessment", "assessment_type"])
    e = e.merge(a, on="id_assessment", validate="m:1", how="left")
    check(
        not e.assessment_type.isna().any() and e.is_banked.isin([0, 1]).all(),
        "Invalid assessments",
    )
    e = e.loc[
        e.is_banked.eq(0)
        & e.assessment_type.ne("Exam")
        & e.date_submitted.between(0, 84)
    ].merge(lookup, on=K, validate="m:1")
    dup = e.duplicated(K + ["id_assessment"]).sum()
    e = e.sort_values("date_submitted").drop_duplicates(K + ["id_assessment"])
    np.add.at(daily, (e.row.to_numpy(int), 4, e.date_submitted.to_numpy(int)), 1)
    audit.update(
        vle_raw=raw,
        vle_used=used,
        clicks=total,
        assessment_duplicates=dup,
        submissions=len(e),
    )
    return daily


@dataclass
class Batch:
    role: str
    mod: str
    pres: str
    t: int
    g: pd.DataFrame
    daily: np.ndarray

    @property
    def y(self):
        return self.g.date_unregistration.notna().to_numpy(np.int8)

    @property
    def n(self):
        return len(self.g)

    @property
    def ids(self):
        return self.g.student.to_numpy()


def batches(r, daily, role):
    for (mod, pres), grp in r[r.role == role].groupby(K[:2], sort=True):
        for t in DAYS:
            g = grp.loc[
                (grp.date_registration <= t)
                & (grp.date_unregistration.fillna(np.inf) > t)
            ]
            if len(g):
                yield Batch(role, mod, pres, t, g, daily[g.row.to_numpy(), :, : t + 1])


def delays(b, regime, rep, seed):
    # Fully keyed streams keep the scenario invariant to iteration order and role sizes.
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                seed,
                ROLES.index(b.role),
                ord(b.mod[0]),
                int(b.pres[:4]),
                ord(b.pres[-1]),
                b.t,
                REGIMES.index(regime),
                rep,
            ]
        )
    )
    lag = rng.integers(1, 15, 5)
    if regime == "common":
        lag[:] = lag[0]
    if regime == "mixed":
        lag[rng.random(5) < 0.5] = 0
    return lag, rng.random(32)


def cost(lag, arm):
    if arm == "unit":
        return np.ones_like(lag, float)
    if arm == "unequal":
        return np.broadcast_to([1.0, 2.0, 1.0, 2.0, 3.0], lag.shape)
    if arm == "age":
        return 1 + lag / 14
    raise ValueError(arm)


def feasible(lags, arm, B):
    lags = np.atleast_2d(lags)
    c = cost(lags, arm) @ M.T
    ok = (c <= B + 1e-9) & ((lags == 0).astype(int) @ M.T == 0)
    return c, ok


def decide(scores, c, ok):
    # Final tie break: lower cost, then smaller cardinality and lexicographic order.
    s = np.where(ok, np.round(scores, 12), -np.inf)
    return np.argmin(np.where(s == s.max(-1, keepdims=True), c, np.inf), axis=-1)



def sources(folder):
    return {name: sha(folder / (name + ".csv")) for name in TABLES}


def prepare(folder, out, seed, cohort, cache, fingerprint):
    """Cache only data indexed by the exact same roster keys, never a trained model."""
    r, audit = roster(folder, out, seed, cohort)
    key = hashlib.sha256(pd.util.hash_pandas_object(r[K], index=False).values.tobytes()).hexdigest()
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / (cohort + ".npy")
    meta = path.with_suffix(".json")
    tag = dict(inputs=fingerprint, keys=key, loader=sha(Path(__file__)))
    cached = json.loads(meta.read_text()) if meta.exists() and path.exists() else {}
    if cached.get("tag") == tag and cached.get("sha") == sha(path):
        daily = np.load(path, mmap_mode="r", allow_pickle=False)
        audit.update(cached["events"])
    else:
        counts = {}
        daily = events(folder, r, counts, 250000)
        audit.update(counts)
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.save(f, daily, allow_pickle=False)
        tmp.replace(path)
        write(cache, meta.name, dict(tag=tag, events=counts, sha=sha(path)))
    check(daily.shape == (len(r), 5, 85), "Incorrect timeline")
    write(out, "audit.json", audit)
    return r, daily
