"""Verify zero data leakage (by both case_id and exact F_raw load_sha256) across
NREL 5-MW and IEA 10/15/22-MW splits, and verify Source_Data.xlsx matches all CSV mirrors.

Uses explicit RuntimeError checks (never `assert`) so `python -O` cannot bypass validation.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _check_sha_format(series: pd.Series, label: str) -> None:
    _req(bool(series.notna().all()), f"Missing load_sha256 in {label}!")
    bad = [
        repr(v) for v in series.tolist()
        if not (isinstance(v, str) and len(v) == 64 and SHA256_RE.fullmatch(v) is not None)
    ]
    _req(len(bad) == 0, f"Malformed SHA-256 hex digest(s) in {label}: {bad[:3]}")


def main():
    # 1. NREL 5-MW split leakage audit (within-split & cross-split case_id + exact load_sha256)
    nrel = pd.read_csv(ROOT / "configs/splits_manifest_nrel5mw.csv")
    expected_nrel = {"train_140": 140, "val_31": 31, "test_main31": 31, "test_cont20s": 5, "test_aero9_iecA": 9}
    _req(len(nrel) == sum(expected_nrel.values()), f"Unexpected NREL manifest total rows {len(nrel)}")
    _req(set(nrel["split"].unique()) == set(expected_nrel.keys()), f"Unexpected NREL split labels: {set(nrel['split'].unique())}")
    _check_sha_format(nrel["load_sha256"], "NREL 5-MW manifest")

    for sp_name, exp_n in expected_nrel.items():
        sub = nrel[nrel["split"] == sp_name]
        _req(len(sub) == exp_n, f"NREL split {sp_name} expected {exp_n} rows, got {len(sub)}")
        _req(bool(sub["case_id"].notna().all()) and sub["case_id"].nunique() == exp_n, f"Within-split duplicate/NA case_id in NREL {sp_name}!")
        _req(sub["load_sha256"].nunique() == exp_n, f"Within-split duplicate load_sha256 in NREL {sp_name}!")

    tr = nrel[nrel["split"] == "train_140"]
    va = nrel[nrel["split"] == "val_31"]
    te = nrel[nrel["split"] == "test_main31"]
    c20 = nrel[nrel["split"] == "test_cont20s"]
    aero = nrel[nrel["split"] == "test_aero9_iecA"]

    # Mutually disjoint core splits (train_140, val_31, test_main31) + strict train/val isolation from cont20s & aero9
    pairs_disjoint = [
        ("train_140", tr, "val_31", va),
        ("train_140", tr, "test_main31", te),
        ("val_31", va, "test_main31", te),
        ("train_140", tr, "test_aero9_iecA", aero),
        ("val_31", va, "test_aero9_iecA", aero),
        ("test_main31", te, "test_aero9_iecA", aero),
        ("train_140", tr, "test_cont20s", c20),
        ("val_31", va, "test_cont20s", c20),
        ("test_cont20s", c20, "test_aero9_iecA", aero),
    ]
    for n1, d1, n2, d2 in pairs_disjoint:
        for col in ("case_id", "load_sha256"):
            ov = set(d1[col]) & set(d2[col])
            _req(len(ov) == 0, f"NREL leakage between {n1} and {n2} on {col}: {sorted(ov)[:3]}")

    # All 216 NREL F_raw SHA-256 digests are globally distinct (20-s loads differ in length/hash from 10-s loads)
    _req(nrel["load_sha256"].nunique() == len(nrel), "Cross-split duplicate load_sha256 inside NREL manifest!")

    # Explicit non-leakage parent whitelist for the 5 20-s continuation cases (must come strictly from test_main31)
    if "parent_case_id" in c20.columns:
        parents = set(c20["parent_case_id"].dropna().astype(str))
        _req(len(parents) == 5, f"Expected 5 documented parent_case_id values in test_cont20s, got {len(parents)}")
        _req(parents.issubset(set(te["case_id"])), f"test_cont20s parent_case_id not subset of test_main31: {parents - set(te['case_id'])}")
        _req(len(parents & set(tr["case_id"])) == 0 and len(parents & set(va["case_id"])) == 0, "test_cont20s parent overlaps train/val!")
    print("[PASS] NREL 5-MW manifest (216/216): zero train/val/test/aero/cont20s leakage by case_id and load_sha256.")

    # 2. IEA 10/15/22-MW split leakage audit (per-split, per-blade, AND global cross-blade uniqueness)
    iea = pd.read_csv(ROOT / "configs/splits_manifest_iea_cross_blade.csv")
    expected_iea = {
        ("iea10mw", "test20"): 20,
        ("iea15mw", "train24"): 24, ("iea15mw", "valid6"): 6, ("iea15mw", "test20"): 20,
        ("iea22mw", "train24"): 24, ("iea22mw", "valid6"): 6, ("iea22mw", "test20"): 20,
    }
    _req(len(iea) == sum(expected_iea.values()), f"Unexpected IEA manifest total rows {len(iea)}")
    _check_sha_format(iea["load_sha256"], "IEA cross-blade manifest")
    for (blade, sp_name), exp_n in expected_iea.items():
        sub = iea[(iea["blade"] == blade) & (iea["split"] == sp_name)]
        _req(len(sub) == exp_n, f"IEA ({blade}, {sp_name}) expected {exp_n} rows, got {len(sub)}")
        _req(bool(sub["case_id"].notna().all()) and sub["case_id"].nunique() == exp_n, f"Duplicate/NA case_id in ({blade}, {sp_name})")
        _req(sub["load_sha256"].nunique() == exp_n, f"Duplicate load_sha256 in ({blade}, {sp_name})")
    for blade, expected in (("iea10mw", 20), ("iea15mw", 50), ("iea22mw", 50)):
        sub = iea[iea["blade"] == blade]
        _req(len(sub) == expected, f"Unexpected {blade} count {len(sub)}")
        _req(sub["case_id"].nunique() == expected, f"Cross-split duplicate case_id in {blade}")
        _req(sub["load_sha256"].nunique() == expected, f"Cross-split duplicate load_sha256 in {blade}")
    _req(iea["load_sha256"].nunique() == len(iea), "Cross-blade duplicate load_sha256 across IEA 10/15/22-MW!")
    _req(len(set(nrel["load_sha256"]) & set(iea["load_sha256"])) == 0, "load_sha256 overlap between NREL 5-MW and IEA manifests!")
    print("[PASS] IEA 10/15/22-MW manifests (120/120): exact per-split counts & 336/336 globally unique load_sha256.")

    # 3. 500-case screening manifest audit
    scr = pd.read_csv(ROOT / "configs/screening500_manifest.csv")
    _req(len(scr) == 500 and bool(scr["case_id"].notna().all()) and scr["case_id"].nunique() == 500, "Invalid screening500 manifest counts/IDs")
    _req(len(set(scr["case_id"]) & set(nrel["case_id"])) == 0, "screening500 overlaps NREL case_id!")
    _req(len(set(scr["case_id"]) & set(iea["case_id"])) == 0, "screening500 overlaps IEA case_id!")
    print("[PASS] 500-case engineering screening manifest: 500 unique cases, disjoint from NREL & IEA splits.")

    # 4. Source_Data.xlsx full sheet-by-sheet & cell-by-cell verification (numeric + string + index mapping)
    xlsx = ROOT / "source_data/Source_Data.xlsx"
    csv_dir = ROOT / "source_data/csv"
    xl = pd.ExcelFile(xlsx)
    csv_files = sorted(csv_dir.glob("*.csv"))
    _req(len(xl.sheet_names) == len(csv_files), f"Sheet count {len(xl.sheet_names)} != CSV count {len(csv_files)}")
    _req("00_Index_Mapping" in xl.sheet_names, "Missing 00_Index_Mapping sheet")
    idx_df = pd.read_csv(csv_dir / "00_Index_Mapping.csv")
    expected_data_sheets = [s for s in xl.sheet_names if s != "00_Index_Mapping"]
    _req(list(idx_df["sheet_name"].astype(str)) == expected_data_sheets, "00_Index_Mapping.csv sheet_name list does not match workbook sheets!")
    for sh in xl.sheet_names:
        df_x = xl.parse(sh)
        df_c = pd.read_csv(csv_dir / f"{sh}.csv")
        _req(list(df_x.columns) == list(df_c.columns), f"Column mismatch in {sh}")
        _req(len(df_x) == len(df_c), f"Row mismatch in {sh}")
        for col in df_x.columns:
            x_num = pd.api.types.is_numeric_dtype(df_x[col])
            c_num = pd.api.types.is_numeric_dtype(df_c[col])
            if x_num and c_num:
                a = df_x[col].to_numpy(dtype=float)
                b = df_c[col].to_numpy(dtype=float)
                mask = ~np.isnan(a)
                _req(bool(np.array_equal(mask, ~np.isnan(b))), f"NaN mask mismatch in {sh}.{col}")
                if mask.any():
                    _req(bool(np.allclose(a[mask], b[mask], rtol=1e-10, atol=1e-12)), f"Numeric mismatch in {sh}.{col}")
            else:
                _req(x_num == c_num, f"Dtype mismatch in {sh}.{col}")
                sx = df_x[col].fillna("__NA__").astype(str).tolist()
                sc = df_c[col].fillna("__NA__").astype(str).tolist()
                _req(sx == sc, f"String/value mismatch in {sh}.{col}")
    print(f"[PASS] Source_Data.xlsx verified cell-by-cell (numeric, string & index mapping) against all {len(xl.sheet_names)} CSV mirrors (0 discrepancies).")


if __name__ == "__main__":
    main()
