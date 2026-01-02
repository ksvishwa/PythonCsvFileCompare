
#!/usr/bin/env python3
import argparse
import json
import sqlite3
import pandas as pd
from pathlib import Path
from itertools import islice
import sys
import traceback
import time


# -----------------------------
# Helpers
# -----------------------------
def q(name: str) -> str:
    return f'"{name}"'


def batched(iterable, n: int):
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch


def ensure_df(cols):
    return pd.DataFrame(columns=cols)


def safe_to_sql(df: pd.DataFrame, table: str, con: sqlite3.Connection):
    if not df.empty:
        df.to_sql(table, con, if_exists="append", index=False)


def normalize_cols(cols):
    # Strip BOM and whitespace from headers; keep case intact
    return [c.replace("\ufeff", "").strip() if isinstance(c, str) else c for c in cols]


def write_skeleton_excel(excel_path: Path, key_column: str):
    # Create an empty workbook upfront (so you always have a file)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as xw:
        ensure_df(["difference_type", "column"]).to_excel(xw, sheet_name="Schema_Diff", index=False)
        pd.DataFrame([
            {"direction": "Missing in Target (keys present in Source only)", "count": 0},
            {"direction": "Missing in Source (keys present in Target only)", "count": 0},
        ]).to_excel(xw, sheet_name="MissingKeys_Summary", index=False)
        ensure_df([key_column]).to_excel(xw, sheet_name="MissingKeys_Target_List_Sampled", index=False)
        ensure_df([key_column]).to_excel(xw, sheet_name="MissingKeys_Source_List", index=False)
        ensure_df(["column", "mismatch_count", "source_null_only", "target_null_only", "both_null"]).to_excel(
            xw, sheet_name="ValueMismatch_Summary", index=False
        )
        ensure_df(["change_type", key_column, "column", "source_value", "target_value"]).to_excel(
            xw, sheet_name="Content_Changes", index=False
        )
        pd.DataFrame([{"note": "Skeleton workbook created"}]).to_excel(xw, sheet_name="Run_Stats", index=False)


# -----------------------------
# Core runner
# -----------------------------
def run(cfg: dict) -> bool:
    # Output paths and logger
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_report = output_dir / cfg["excel_filename"]
    sqlite_db = output_dir / cfg["sqlite_filename"]
    run_log = output_dir / cfg["run_log_filename"]

    def log(msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    start = time.time()
    run_log.write_text("", encoding="utf-8")

    # Resolve paths (Windows-friendly)
    source_csv = str(Path(cfg["source"]).resolve())
    target_csv = str(Path(cfg["target"]).resolve())
    key_column = cfg["key"]

    # Always write skeleton first
    try:
        write_skeleton_excel(excel_report, key_column)
        log(f"Skeleton Excel written: {excel_report.resolve()}")
    except Exception as e:
        log(f"ERROR: Failed to write skeleton Excel: {e}")
        return False

    # Basic checks
    if not Path(source_csv).exists():
        log(f"ERROR: Source file not found: {source_csv}")
        return False
    if not Path(target_csv).exists():
        log(f"ERROR: Target file not found: {target_csv}")
        return False

    # Read and normalize headers
    log("Reading headers...")
    src_hdr = pd.read_csv(
        source_csv, nrows=0, sep=cfg["delimiter"], encoding=cfg["encoding"], low_memory=cfg["low_memory"]
    ).columns.tolist()
    tgt_hdr = pd.read_csv(
        target_csv, nrows=0, sep=cfg["delimiter"], encoding=cfg["encoding"], low_memory=cfg["low_memory"]
    ).columns.tolist()
    source_cols = normalize_cols(src_hdr)
    target_cols = normalize_cols(tgt_hdr)

    if key_column not in source_cols or key_column not in target_cols:
        log(f"ERROR: Key column '{key_column}' missing after header normalization.")
        # Preserve error details in Run_Stats
        with pd.ExcelWriter(excel_report, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
            pd.DataFrame([{
                "source_csv": source_csv,
                "target_csv": target_csv,
                "key_column": key_column,
                "delimiter": cfg["delimiter"],
                "encoding": cfg["encoding"],
                "error": "Key column missing in one or both files",
                "script_duration_seconds": round(time.time() - start, 2),
            }]).to_excel(xw, sheet_name="Run_Stats", index=False)
        return False

    missing_in_target = sorted(set(source_cols) - set(target_cols))
    missing_in_source = sorted(set(target_cols) - set(source_cols))
    common_cols = sorted(set(source_cols).intersection(target_cols))
    compare_cols = [c for c in common_cols if c != key_column]

    log(f"Columns Source={len(source_cols)} Target={len(target_cols)} | Common={len(common_cols)} | Compare={len(compare_cols)}")
    log(f"Missing in Target: {missing_in_target}")
    log(f"Missing in Source: {missing_in_source}")

    # SQLite setup and ingest Target
    log("Setting up SQLite and ingesting Target...")
    con = sqlite3.connect(sqlite_db)
    cur = con.cursor()
    cur.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
    """)
    con.commit()

    target_col_defs = ", ".join([f'{q(c)} TEXT' for c in set([key_column] + compare_cols)])
    cur.execute(f"CREATE TABLE IF NOT EXISTS target ({target_col_defs});")
    con.commit()

    total_target_rows = 0
    for chunk in pd.read_csv(
        target_csv,
        chunksize=cfg["chunk_size"],
        dtype=str,
        sep=cfg["delimiter"],
        encoding=cfg["encoding"],
        on_bad_lines=cfg["on_bad_lines"],
        low_memory=cfg["low_memory"],
    ):
        chunk.columns = normalize_cols(chunk.columns.tolist())
        keep = [col for col in [key_column] + compare_cols if col in chunk.columns]
        if not keep:
            continue
        safe_to_sql(chunk[keep], "target", con)
        total_target_rows += len(chunk)

    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_target_key ON target({q(key_column)});")
    con.commit()
    log(f"Target rows ingested: {total_target_rows}")

    if cfg["deduplicate_target_on_key"]:
        log("Deduplicating Target by key (first row per key)...")
        cur.executescript(f"""
            DROP TABLE IF EXISTS target_dedup;
            CREATE TABLE target_dedup AS
            SELECT t.*
            FROM target t
            JOIN (
                SELECT {q(key_column)}, MIN(rowid) AS min_rowid
                FROM target
                GROUP BY {q(key_column)}
            ) m
            ON t.rowid = m.min_rowid;
            DROP TABLE target;
            ALTER TABLE target_dedup RENAME TO target;
            CREATE INDEX IF NOT EXISTS idx_target_key ON target({q(key_column)});
        """)
        con.commit()

    # Source keys table
    cur.execute(f"CREATE TABLE IF NOT EXISTS source_keys ({q(key_column)} TEXT);")
    cur.execute(f"CREATE INDEX IF NOT EXISTS idx_source_keys ON source_keys({q(key_column)});")
    con.commit()

    # Caps
    max_missing_rows_samples = cfg.get("max_missing_rows_samples", 5000)
    max_samples_per_column = cfg.get("max_samples_per_column", 2000)

    # Scan Source
    mismatch_counts = {c: 0 for c in compare_cols}
    source_null_only = {c: 0 for c in compare_cols}
    target_null_only = {c: 0 for c in compare_cols}
    both_null = {c: 0 for c in compare_cols}

    value_diff_samples = []  # normalized samples for Content_Changes
    missing_keys_in_target_sample_list = []  # list of keys missing in Target (sampled)
    total_missing_keys_in_target = 0
    total_source_rows = 0
    MAX_SQL_PARAMS = cfg["max_sql_params"]

    log("Scanning Source in chunks...")
    for chunk in pd.read_csv(
        source_csv,
        chunksize=cfg["chunk_size"],
        dtype=str,
        sep=cfg["delimiter"],
        encoding=cfg["encoding"],
        on_bad_lines=cfg["on_bad_lines"],
        low_memory=cfg["low_memory"],
    ):
        chunk.columns = normalize_cols(chunk.columns.tolist())
        if key_column not in chunk.columns:
            log("WARNING: Key column missing in this Source chunk after normalization. Skipping.")
            continue

        # Record keys
        safe_to_sql(chunk[[key_column]].dropna().astype(str), "source_keys", con)

        # Restrict to needed columns
        need_cols = [key_column] + compare_cols
        present_cols = [c for c in need_cols if c in chunk.columns]
        src_chunk = chunk[present_cols].copy()
        total_source_rows += len(src_chunk)

        # Unique keys in this chunk
        keys_series = src_chunk[key_column].dropna().astype(str)
        unique_keys = keys_series.unique().tolist()
        if not unique_keys:
            continue

        # Merge in batches to respect SQLite 999 param limit
        merged_parts = []
        select_cols = [key_column] + compare_cols
        for batch in batched(unique_keys, MAX_SQL_PARAMS):
            placeholders = ",".join(["?"] * len(batch))
            target_subset = pd.read_sql_query(
                f"SELECT {', '.join(q(c) for c in select_cols)} "
                f"FROM target WHERE {q(key_column)} IN ({placeholders})",
                con, params=batch
            )
            merged_parts.append(src_chunk.merge(target_subset, on=key_column, how="left", suffixes=("_src", "_tgt")))

        if merged_parts:
            merged = pd.concat(merged_parts, ignore_index=True)
        else:
            # Treat all as missing in Target in this batch
            merged = src_chunk.copy()
            for c in compare_cols:
                merged[f"{c}_tgt"] = pd.NA
            merged.rename(columns={c: f"{c}_src" for c in compare_cols}, inplace=True)

        # Missing in Target (all target cols NaN)
        if compare_cols:
            tgt_cols = [f"{c}_tgt" for c in compare_cols]
            missing_mask = merged[tgt_cols].isna().all(axis=1)
        else:
            missing_mask = merged[key_column].isna()

        missing_rows = merged.loc[missing_mask]
        total_missing_keys_in_target += int(missing_rows.shape[0])

        # Sample list of keys missing in Target (for "MissingKeys_Target_List_Sampled")
        if not missing_rows.empty and len(missing_keys_in_target_sample_list) < max_missing_rows_samples:
            sample_needed = max_missing_rows_samples - len(missing_keys_in_target_sample_list)
            add_keys = missing_rows[key_column].dropna().astype(str).head(sample_needed).tolist()
            missing_keys_in_target_sample_list.extend(add_keys)

        # Keys present in both → diffs & nulls
        present = merged.loc[~missing_mask]
        for c in compare_cols:
            src = present.get(f"{c}_src")
            tgt = present.get(f"{c}_tgt")
            if src is None or tgt is None:
                continue

            # Null analysis counts (for summary sheet)
            src_isna = src.isna()
            tgt_isna = tgt.isna()
            source_null_only[c] += int((src_isna & ~tgt_isna).sum())
            target_null_only[c] += int((~src_isna & tgt_isna).sum())
            both_null[c] += int((src_isna & tgt_isna).sum())

            # Value mismatch
            mm = src.fillna("") != tgt.fillna("")
            mismatch_counts[c] += int(mm.sum())

            # Collect normalized "Value Changed" samples (capped)
            existing_for_c = sum(1 for s in value_diff_samples if s["column"] == c)
            if mm.any() and existing_for_c < max_samples_per_column:
                take = max_samples_per_column - existing_for_c
                samples = present.loc[mm, [key_column, f"{c}_src", f"{c}_tgt"]].head(take)
                for _, r in samples.iterrows():
                    value_diff_samples.append({
                        "change_type": "Value Changed",
                        "key": r[key_column],
                        "column": c,
                        "source_value": r[f"{c}_src"],
                        "target_value": r[f"{c}_tgt"],
                    })

    # Keys missing in Source (Target-only)
    log("Computing keys missing in Source...")
    missing_in_source_keys_df = pd.read_sql_query(
        f"""
        SELECT t.{q(key_column)} AS {q(key_column)}
        FROM target t
        LEFT JOIN source_keys s ON s.{q(key_column)} = t.{q(key_column)}
        WHERE s.{q(key_column)} IS NULL
        """, con
    )
    total_missing_keys_in_source = int(missing_in_source_keys_df.shape[0])

    # Build Content_Changes — ONLY value differences (keys present in both)
    content_changes_rows = []
    for d in value_diff_samples:
        content_changes_rows.append({
            "change_type": "Value Changed",
            key_column: d["key"],
            "column": d["column"],
            "source_value": d["source_value"],
            "target_value": d["target_value"],
        })

    content_changes_df = pd.DataFrame(
        content_changes_rows, columns=["change_type", key_column, "column", "source_value", "target_value"]
    ).sort_values(by=[key_column, "column", "change_type"], kind="stable").reset_index(drop=True)

    # Summaries and lists
    schema_rows = []
    schema_rows += [{"difference_type": "Column Missing in Target", "column": c} for c in missing_in_target]
    schema_rows += [{"difference_type": "Column Missing in Source", "column": c} for c in missing_in_source]
    schema_df = pd.DataFrame(schema_rows) if schema_rows else ensure_df(["difference_type", "column"])

    missing_keys_summary_df = pd.DataFrame([
        {"direction": "Missing in Target (keys present in Source only)", "count": total_missing_keys_in_target},
        {"direction": "Missing in Source (keys present in Target only)", "count": total_missing_keys_in_source},
    ])

    # Lists of missing keys
    missing_keys_in_target_list_df = pd.DataFrame({key_column: sorted(set(missing_keys_in_target_sample_list))}) \
        if missing_keys_in_target_sample_list else ensure_df([key_column])
    missing_keys_in_source_list_df = missing_in_source_keys_df if not missing_in_source_keys_df.empty else ensure_df([key_column])

    # Per-column mismatch + nulls
    mismatch_summary_df = pd.DataFrame([
        {
            "column": c,
            "mismatch_count": mismatch_counts[c],
            "source_null_only": source_null_only[c],
            "target_null_only": target_null_only[c],
            "both_null": both_null[c],
        }
        for c in compare_cols
    ]) if compare_cols else ensure_df(["column", "mismatch_count", "source_null_only", "target_null_only", "both_null"])

    # Run stats
    run_stats_df = pd.DataFrame([{
        "source_csv": source_csv,
        "target_csv": target_csv,
        "key_column": key_column,
        "delimiter": cfg["delimiter"],
        "encoding": cfg["encoding"],
        "source_rows_scanned": total_source_rows,
        "target_rows_ingested": total_target_rows,
        "compare_columns_count": len(compare_cols),
        "missing_keys_in_target_count": total_missing_keys_in_target,
        "missing_keys_in_source_count": total_missing_keys_in_source,
        "content_changes_rows": len(content_changes_df),
        "script_duration_seconds": round(time.time() - start, 2),
    }])

    # Write final Excel (replace skeleton sheets)
    log(f"Updating Excel: {excel_report} ...")
    with pd.ExcelWriter(excel_report, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
        schema_df.to_excel(xw, sheet_name="Schema_Diff", index=False)
        missing_keys_summary_df.to_excel(xw, sheet_name="MissingKeys_Summary", index=False)
        missing_keys_in_target_list_df.to_excel(xw, sheet_name="MissingKeys_Target_List_Sampled", index=False)
        missing_keys_in_source_list_df.to_excel(xw, sheet_name="MissingKeys_Source_List", index=False)
        mismatch_summary_df.to_excel(xw, sheet_name="ValueMismatch_Summary", index=False)
        content_changes_df.to_excel(xw, sheet_name="Content_Changes", index=False)
        run_stats_df.to_excel(xw, sheet_name="Run_Stats", index=False)

    log("✅ Excel report updated successfully.")
    con.close()
    return True


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Compare large CSVs (Source vs Target) using SQLite+pandas and write a unified Excel report."
    )
    p.add_argument("--source", required=True, help="Path to Source CSV")
    p.add_argument("--target", required=True, help="Path to Target CSV")
    p.add_argument("--key", required=True, help="Primary key column present in both files")

    # CSV parse settings
    p.add_argument("--delimiter", default=",", help="CSV delimiter: ',', '|', or '\\t'")
    p.add_argument("--encoding", default="utf-8", help="CSV encoding: 'utf-8', 'latin-1', etc.")
    p.add_argument("--on-bad-lines", default="warn", choices=["skip", "warn"], help="Bad line handling (default: warn)")
    p.add_argument("--low-memory", action="store_true", help="Enable pandas low_memory mode")

    # Scale settings
    p.add_argument("--chunk-size", type=int, default=500000, help="Rows per chunk (default: 500k)")
    p.add_argument("--max-sql-params", type=int, default=900, help="SQLite IN() batch size (< 999)")

    # Output settings
    p.add_argument("--output-dir", default="compare_report_sqlite_excel", help="Output directory")
    p.add_argument("--excel-filename", default="comparison_report.xlsx", help="Excel filename")
    p.add_argument("--sqlite-filename", default="compare.db", help="SQLite filename")
    p.add_argument("--run-log-filename", default="run_log.txt", help="Run log filename")

    # Behavior toggles
    p.add_argument("--dedup-target", dest="deduplicate_target_on_key", action="store_true",
                   help="Deduplicate Target by key (keep first row deterministically)")
    p.add_argument("--no-dedup-target", dest="deduplicate_target_on_key", action="store_false",
                   help="Do not deduplicate Target")
    p.set_defaults(deduplicate_target_on_key=True)

    # Caps (to keep Excel manageable)
    p.add_argument("--max-missing-rows-samples", type=int, default=5000,
                   help="Max sampled keys shown in MissingKeys_Target_List_Sampled (default: 5000).")
    p.add_argument("--max-samples-per-column", type=int, default=2000,
                   help="Max 'Value Changed' samples per column in Content_Changes (default: 2000).")

    # Optional JSON overrides
    p.add_argument("--config-json", help="Optional JSON config path")
    return p.parse_args()


def build_config(args):
    cfg = {
        "source": args.source,
        "target": args.target,
        "key": args.key,
        "delimiter": args.delimiter,
        "encoding": args.encoding,
        "on_bad_lines": args.on_bad_lines,
        "low_memory": args.low_memory,
        "chunk_size": args.chunk_size,
        "max_sql_params": args.max_sql_params,
        "output_dir": args.output_dir,
        "excel_filename": args.excel_filename,
        "sqlite_filename": args.sqlite_filename,
        "run_log_filename": args.run_log_filename,
        "deduplicate_target_on_key": args.deduplicate_target_on_key,
        "max_missing_rows_samples": args.max_missing_rows_samples,
        "max_samples_per_column": args.max_samples_per_column,
    }
    if args.config_json:
        p = Path(args.config_json)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            cfg.update(overrides)
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)

    # Ensure openpyxl is installed
    try:
        import openpyxl  # noqa: F401
    except Exception:
        print("ERROR: openpyxl is required. Install: pip install openpyxl")
        sys.exit(1)

    try:
        ok = run(cfg)
        if not ok:
            print("⚠️ Report skeleton generated only. Check run_log.txt in the output directory for details.")
            sys.exit(2)
    except Exception:
        err = "".join(traceback.format_exception(*sys.exc_info()))
        print(err)
        out_dir = Path(cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / cfg["run_log_filename"]).write_text(err, encoding="utf-8")
        print("❌ Failed. See run_log.txt for details.")
        sys.exit(3)


if __name__ == "__main__":
   main()

   
