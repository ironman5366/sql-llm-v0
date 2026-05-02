"""
Olympic Dataset Large-Scale Forgetting Experiment.

Stress-tests LLM-as-database with incremental tranches from the 120 Years of
Olympic History dataset. Inserts data in 10 tranches with random UPDATEs between
commits, evaluates recall after each tranche against an in-memory DuckDB ground
truth table.

Usage:
  # Terminal 1: start server
  CUDA_VISIBLE_DEVICES=0 TRAIN_BUDGET=600 uv run python llm_server.py --port 8000

  # Terminal 2: run experiment
  uv run python experiment_olympic.py --port 8000 --mode fast
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXT_PATH = os.path.join(os.path.dirname(__file__), "ext", "build", "sql_llm.duckdb_extension")
CSV_PATH = os.path.join(os.path.dirname(__file__), "datasets", "kaggle", "athlete_events.csv")

# Row counts are fixed and must not be changed by anyone (human or AI).
FAST_MODE_ROWS = 10_000   # DO NOT MODIFY — fixed experiment parameter
FULL_MODE_ROWS = None     # DO NOT MODIFY — None means entire dataset

TABLE_NAME = "olympic_history"
TRUTH_TABLE = "validation_olympic_history"

# Schema definition — composite PK (id, name, year, event) uniquely identifies
# each Olympic event entry. ID alone is athlete-level (not unique per event).
COLUMNS = [
    ("ID", "id", "INTEGER", True),        # (csv_name, sql_name, type, is_pk)
    ("Name", "name", "VARCHAR", True),
    ("Sex", "sex", "VARCHAR", False),
    ("Age", "age", "INTEGER", False),
    ("Height", "height", "INTEGER", False),
    ("Weight", "weight", "FLOAT", False),
    ("Team", "team", "VARCHAR", False),
    ("NOC", "noc", "VARCHAR", False),
    ("Games", "games", "VARCHAR", False),
    ("Year", "year", "INTEGER", True),
    ("Season", "season", "VARCHAR", False),
    ("City", "city", "VARCHAR", False),
    ("Sport", "sport", "VARCHAR", False),
    ("Event", "event", "VARCHAR", True),
    ("Medal", "medal", "VARCHAR", False),
]

SQL_NAMES = [c[1] for c in COLUMNS]
PK_NAMES = [c[1] for c in COLUMNS if c[3]]      # [id, name, year, event]
NON_PK_NAMES = [c[1] for c in COLUMNS if not c[3]]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sql_value(val, dtype):
    """Format a value for SQL insertion."""
    if val is None:
        return "NULL"
    if dtype in ("INTEGER", "FLOAT"):
        try:
            if dtype == "INTEGER":
                return str(int(val))
            return str(float(val))
        except (ValueError, TypeError):
            return "NULL"
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def values_match(predicted, expected, dtype="VARCHAR"):
    """Fuzzy comparison matching prepare.py:_values_match."""
    if predicted is None and expected is None:
        return True
    if predicted is None or expected is None:
        return False
    pred = str(predicted).strip().lower()
    exp = str(expected).strip().lower()
    if pred == exp:
        return True
    if exp in pred:
        return True
    try:
        pred_num = float(pred)
        exp_num = float(exp)
        if exp_num == 0:
            return abs(pred_num) < 0.01
        return abs(pred_num - exp_num) / max(abs(exp_num), 1e-10) < 0.01
    except (ValueError, TypeError):
        pass
    return False


def load_csv(path, max_rows=None):
    """Load the Olympic CSV, replacing NA with None. Deduplicates by composite PK."""
    rows = []
    seen_keys = set()
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_rows and len(rows) >= max_rows:
                break
            # Dedup by composite PK
            pk_key = tuple(row.get(csv_name, "") for csv_name, _, _, is_pk in COLUMNS if is_pk)
            if pk_key in seen_keys:
                continue
            seen_keys.add(pk_key)

            cleaned = {}
            for csv_name, sql_name, dtype, _ in COLUMNS:
                val = row.get(csv_name, "")
                if val == "NA" or val == "" or val is None:
                    cleaned[sql_name] = None
                elif dtype == "INTEGER":
                    try:
                        cleaned[sql_name] = int(val)
                    except (ValueError, TypeError):
                        cleaned[sql_name] = None
                elif dtype == "FLOAT":
                    try:
                        cleaned[sql_name] = float(val)
                    except (ValueError, TypeError):
                        cleaned[sql_name] = None
                else:
                    cleaned[sql_name] = str(val)
            rows.append(cleaned)
    return rows


def build_create_table_sql(table_name):
    """Generate CREATE TABLE DDL with composite PK."""
    col_defs = []
    for _, sql_name, dtype, _ in COLUMNS:
        col_defs.append(f"{sql_name} {dtype}")
    pk_clause = f", PRIMARY KEY ({', '.join(PK_NAMES)})"
    return f"CREATE TABLE {table_name} ({', '.join(col_defs)}{pk_clause})"


def build_insert_sql(table_name, row):
    """Generate INSERT statement for a single row."""
    values = []
    for _, sql_name, dtype, _ in COLUMNS:
        values.append(sql_value(row.get(sql_name), dtype))
    col_list = ", ".join(SQL_NAMES)
    val_list = ", ".join(values)
    return f"INSERT INTO {table_name} ({col_list}) VALUES ({val_list})"


def generate_random_updates(inserted_rows, n_single=25, n_batch=2):
    """Generate random UPDATE statements to apply to both tables.

    Returns list of (description, llm_sql, truth_sql) tuples.
    """
    updates = []
    if not inserted_rows:
        return updates

    # Single-row updates: change one column for a random row
    updatable_cols = [
        ("medal", "VARCHAR", ["Gold", "Silver", "Bronze"]),
        ("age", "INTEGER", list(range(16, 45))),
        ("height", "INTEGER", list(range(150, 210))),
        ("weight", "FLOAT", [round(x * 0.1, 1) for x in range(500, 1200)]),
    ]

    sample_size = min(n_single, len(inserted_rows))
    sample_rows = random.sample(inserted_rows, sample_size)

    for row in sample_rows:
        col_name, dtype, choices = random.choice(updatable_cols)
        new_val = random.choice(choices)
        formatted_val = sql_value(new_val, dtype)

        # Build WHERE from composite PK columns
        where_parts = []
        for pk_col in PK_NAMES:
            dtype = next(c[2] for c in COLUMNS if c[1] == pk_col)
            v = row.get(pk_col)
            if v is not None:
                where_parts.append(f"{pk_col} = {sql_value(v, dtype)}")
        if not where_parts:
            continue
        where_clause = " AND ".join(where_parts)

        llm_sql = f"UPDATE llm.{TABLE_NAME} SET {col_name} = {formatted_val} WHERE {where_clause}"
        truth_sql = f"UPDATE {TRUTH_TABLE} SET {col_name} = {formatted_val} WHERE {where_clause}"
        updates.append((f"single-row {col_name}={new_val} where {where_clause[:50]}", llm_sql, truth_sql))

        # Also update the in-memory row dict so subsequent updates use fresh values
        if dtype == "INTEGER":
            row[col_name] = int(new_val)
        elif dtype == "FLOAT":
            row[col_name] = float(new_val)
        else:
            row[col_name] = new_val

    # Batch updates: update multiple rows matching a condition
    batch_templates = []
    # Collect distinct values from inserted rows for batch conditions
    noc_values = list({r["noc"] for r in inserted_rows if r.get("noc")})
    sport_values = list({r["sport"] for r in inserted_rows if r.get("sport")})
    season_values = list({r["season"] for r in inserted_rows if r.get("season")})

    if noc_values:
        noc = random.choice(noc_values)
        batch_templates.append((
            f"batch: set medal=Bronze where noc={noc} and medal is null",
            f"SET medal = 'Bronze' WHERE noc = '{noc}' AND medal IS NULL"
        ))
    if sport_values:
        sport = random.choice(sport_values).replace("'", "''")
        age_bump = random.randint(1, 3)
        batch_templates.append((
            f"batch: set age=age+{age_bump} where sport={sport}",
            f"SET age = age + {age_bump} WHERE sport = '{sport}'"
        ))

    for desc, set_where in batch_templates[:n_batch]:
        llm_sql = f"UPDATE llm.{TABLE_NAME} {set_where}"
        truth_sql = f"UPDATE {TRUTH_TABLE} {set_where}"
        updates.append((desc, llm_sql, truth_sql))

    return updates


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval_count(conn, tranche_num):
    """Compare row counts between LLM and truth."""
    try:
        llm_count = conn.execute(f"SELECT COUNT(*) FROM llm.{TABLE_NAME}").fetchone()
        llm_n = llm_count[0] if llm_count else -1
    except Exception as e:
        llm_n = -1
        print(f"  COUNT(*) on LLM failed: {e}")

    truth_n = conn.execute(f"SELECT COUNT(*) FROM {TRUTH_TABLE}").fetchone()[0]
    match = llm_n == truth_n
    print(f"  COUNT: LLM={llm_n}, Truth={truth_n}, Match={match}")
    return {"tranche": tranche_num, "llm_count": llm_n, "truth_count": truth_n, "match": match}


def eval_row_lookups(conn, tranche_num, sample_size=1024, log_file=None):
    """Per-column multi-key lookup evaluation.

    Since there's no single PK, we identify rows using (id, name, year) and
    query each target column. This tests multi-column WHERE recall.
    """
    # Use the composite PK columns for row identification in WHERE clause
    IDENT_COLS = [(c[1], c[2]) for c in COLUMNS if c[3]]  # PK columns
    # Columns to test as SELECT targets (non-PK columns)
    ident_names = {c[0] for c in IDENT_COLS}
    target_cols = [c[1] for c in COLUMNS if c[1] not in ident_names]

    # Sample rows from truth
    truth_rows = conn.execute(
        f"SELECT * FROM {TRUTH_TABLE} ORDER BY RANDOM() LIMIT {sample_size}"
    ).fetchall()
    truth_col_names = [desc[0] for desc in conn.description]

    results = {col: {"correct": 0, "total": 0, "errors": []} for col in target_cols}
    total_correct = 0
    total_queries = 0

    for truth_row in truth_rows:
        row_dict = dict(zip(truth_col_names, truth_row))

        # Build WHERE clause from identification columns
        where_parts = []
        for ident_col, ident_dtype in IDENT_COLS:
            v = row_dict.get(ident_col)
            if v is not None:
                where_parts.append(f"{ident_col} = {sql_value(v, ident_dtype)}")
        if not where_parts:
            continue
        where_clause = " AND ".join(where_parts)

        for col_name in target_cols:
            expected = row_dict.get(col_name)
            dtype = next(c[2] for c in COLUMNS if c[1] == col_name)

            sql = f"SELECT {col_name} FROM llm.{TABLE_NAME} WHERE {where_clause}"
            try:
                result = conn.execute(sql).fetchone()
                llm_val = result[0] if result else None
            except Exception as e:
                llm_val = None

            match = values_match(llm_val, expected, dtype)
            results[col_name]["total"] += 1
            total_queries += 1
            if match:
                results[col_name]["correct"] += 1
                total_correct += 1
            else:
                if len(results[col_name]["errors"]) < 5:
                    results[col_name]["errors"].append({
                        "where": where_clause[:60], "expected": str(expected), "got": str(llm_val)
                    })

            if log_file:
                log_file.write(json.dumps({
                    "sql": sql, "llm_result": str(llm_val), "expected": str(expected),
                    "match": match, "column": col_name, "query_type": "multi_key_lookup",
                    "tranche": tranche_num,
                }) + "\n")

    # Print summary
    overall = total_correct / total_queries if total_queries > 0 else 0
    print(f"\n  Row Lookup Recall: {total_correct}/{total_queries} = {overall:.1%}")
    print(f"  {'Column':<12} {'Correct':>8} {'Total':>8} {'Recall':>8}")
    print(f"  {'-'*40}")
    for col in target_cols:
        r = results[col]
        pct = r["correct"] / r["total"] if r["total"] > 0 else 0
        print(f"  {col:<12} {r['correct']:>8} {r['total']:>8} {pct:>7.1%}")
        if r["errors"]:
            for e in r["errors"][:2]:
                print(f"    e.g. {e['where']}: expected={e['expected']}, got={e['got']}")

    return {
        "tranche": tranche_num,
        "overall_recall": overall,
        "total_correct": total_correct,
        "total_queries": total_queries,
        "per_column": {col: {
            "recall": r["correct"] / r["total"] if r["total"] > 0 else 0,
            "correct": r["correct"],
            "total": r["total"],
        } for col, r in results.items()},
    }


def eval_complex_queries(conn, tranche_num, log_file=None):
    """Generate and evaluate complex queries against both tables."""
    queries = []

    # Equality on VARCHAR
    for col, vals in [("sex", ["M", "F"]), ("season", ["Summer", "Winter"])]:
        for val in vals:
            queries.append(("equality", col, f"WHERE {col} = '{val}'"))

    # Sample NOC values from truth for equality tests
    try:
        noc_sample = conn.execute(
            f"SELECT DISTINCT noc FROM {TRUTH_TABLE} ORDER BY RANDOM() LIMIT 5"
        ).fetchall()
        for (noc,) in noc_sample:
            queries.append(("equality", "noc", f"WHERE noc = '{noc}'"))
    except Exception:
        pass

    # Numeric comparisons
    queries.append(("numeric_gt", "year", "WHERE year > 2000"))
    queries.append(("numeric_gt", "year", "WHERE year > 1990"))
    queries.append(("numeric_lt", "age", "WHERE age < 20"))
    queries.append(("numeric_lt", "age", "WHERE age < 25"))
    queries.append(("numeric_gte", "height", "WHERE height >= 190"))
    queries.append(("numeric_lte", "weight", "WHERE weight <= 55"))

    # Multi-condition AND
    queries.append(("multi_and", "sex+year", "WHERE sex = 'M' AND year > 2000"))
    queries.append(("multi_and", "sex+season", "WHERE sex = 'F' AND season = 'Winter'"))
    queries.append(("multi_and", "noc+year", "WHERE noc = 'USA' AND year >= 2000"))

    # LIKE (may not be supported yet)
    queries.append(("like", "name", "WHERE name LIKE '%John%'"))
    queries.append(("like", "city", "WHERE city LIKE '%London%'"))

    results_by_type = {}
    all_results = []

    for query_type, desc, where_clause in queries:
        # Get truth count
        try:
            truth_count = conn.execute(
                f"SELECT COUNT(*) FROM {TRUTH_TABLE} {where_clause}"
            ).fetchone()[0]
        except Exception as e:
            truth_count = -1

        # Get LLM count
        llm_count = -1
        error_msg = None
        try:
            llm_count = conn.execute(
                f"SELECT COUNT(*) FROM llm.{TABLE_NAME} {where_clause}"
            ).fetchone()[0]
        except Exception as e:
            error_msg = str(e)

        # Also spot-check: grab a few truth rows and see if LLM returns them
        spot_correct = 0
        spot_total = 0
        if truth_count > 0:
            try:
                pk_select = ", ".join(PK_NAMES)
                spot_rows = conn.execute(
                    f"SELECT {pk_select} FROM {TRUTH_TABLE} {where_clause} ORDER BY RANDOM() LIMIT 10"
                ).fetchall()
                for spot_row in spot_rows:
                    spot_total += 1
                    try:
                        spot_where = []
                        for i, pk_col in enumerate(PK_NAMES):
                            dtype = next(c[2] for c in COLUMNS if c[1] == pk_col)
                            v = spot_row[i]
                            if v is not None:
                                spot_where.append(f"{pk_col} = {sql_value(v, dtype)}")
                        if spot_where:
                            r = conn.execute(
                                f"SELECT {PK_NAMES[0]} FROM llm.{TABLE_NAME} WHERE {' AND '.join(spot_where)}"
                            ).fetchone()
                            if r is not None:
                                spot_correct += 1
                    except Exception:
                        pass
            except Exception:
                pass

        entry = {
            "query_type": query_type,
            "desc": desc,
            "where": where_clause,
            "truth_count": truth_count,
            "llm_count": llm_count,
            "count_match": llm_count == truth_count,
            "spot_correct": spot_correct,
            "spot_total": spot_total,
            "error": error_msg,
        }
        all_results.append(entry)

        if query_type not in results_by_type:
            results_by_type[query_type] = {"correct": 0, "total": 0, "errors": 0}
        results_by_type[query_type]["total"] += 1
        if llm_count == truth_count:
            results_by_type[query_type]["correct"] += 1
        if error_msg:
            results_by_type[query_type]["errors"] += 1

        if log_file:
            log_file.write(json.dumps({
                **entry, "tranche": tranche_num, "query_type_cat": "complex",
            }) + "\n")

    # Print results
    print(f"\n  Complex Query Results:")
    print(f"  {'Type':<12} {'Where':<45} {'Truth':>6} {'LLM':>6} {'Match':>6}")
    print(f"  {'-'*80}")
    for r in all_results:
        match_str = "Y" if r["count_match"] else "N"
        if r["error"]:
            match_str = "ERR"
        print(f"  {r['query_type']:<12} {r['where']:<45} {r['truth_count']:>6} {r['llm_count']:>6} {match_str:>6}")

    print(f"\n  Summary by query type:")
    for qtype, stats in results_by_type.items():
        pct = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"    {qtype}: {stats['correct']}/{stats['total']} count-match ({pct:.0%}), {stats['errors']} errors")

    return {
        "tranche": tranche_num,
        "by_type": results_by_type,
        "details": all_results,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(port, max_rows, n_tranches, eval_sample, seed=42):
    url = f"http://localhost:{port}"

    # Check server health
    try:
        r = requests.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        print(f"Server healthy at {url}")
    except Exception as e:
        print(f"ERROR: Server not reachable at {url}: {e}")
        print(f"Start it with: uv run python llm_server.py --port {port}")
        sys.exit(1)

    # Reset model to clean state (skip if server just started fresh)
    try:
        r = requests.post(f"{url}/reset", timeout=600)
        r.raise_for_status()
        print("Model reset complete.")
    except Exception as e:
        print(f"Reset failed ({e}), assuming fresh server state.")

    # Load dataset
    print(f"\nLoading CSV from {CSV_PATH}...")
    all_rows = load_csv(CSV_PATH, max_rows=max_rows)
    print(f"Loaded {len(all_rows)} rows")

    # Shuffle and split into tranches
    random.seed(seed)
    random.shuffle(all_rows)
    tranche_size = len(all_rows) // n_tranches
    tranches = []
    for i in range(n_tranches):
        start = i * tranche_size
        end = start + tranche_size if i < n_tranches - 1 else len(all_rows)
        tranches.append(all_rows[start:end])

    print(f"Split into {n_tranches} tranches of ~{tranche_size} rows each")

    # Setup output directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"experiments/olympic_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    # Connect DuckDB
    conn = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
    conn.execute(f"LOAD '{EXT_PATH}'")
    conn.execute(f"ATTACH '{url}' AS llm (TYPE SQL_LLM, READ_WRITE)")

    # Create truth table (regular DuckDB)
    truth_ddl = build_create_table_sql(TRUTH_TABLE)
    conn.execute(truth_ddl)
    print(f"Created truth table: {TRUTH_TABLE}")

    # Create LLM table
    llm_ddl = build_create_table_sql(f"llm.{TABLE_NAME}")
    conn.execute("BEGIN TRANSACTION")
    conn.execute(llm_ddl)
    conn.execute("COMMIT")
    print(f"Created LLM table: llm.{TABLE_NAME}")

    # Track all inserted rows for update generation
    all_inserted = []
    all_updates_log = []
    forgetting_curve = []

    experiment_start = time.time()

    for tranche_idx, tranche_rows in enumerate(tranches):
        t_start = time.time()
        print(f"\n{'='*70}")
        print(f"TRANCHE {tranche_idx + 1}/{n_tranches}: {len(tranche_rows)} rows")
        print(f"{'='*70}")

        # --- INSERT ---
        print(f"  Inserting {len(tranche_rows)} rows...")
        t_insert = time.time()

        # Insert into truth table first (separate transaction — DuckDB can't
        # write to two attached databases in a single transaction)
        for row in tranche_rows:
            truth_sql = build_insert_sql(TRUTH_TABLE, row)
            conn.execute(truth_sql)

        # Insert into LLM table
        conn.execute("BEGIN TRANSACTION")
        for row in tranche_rows:
            llm_sql = build_insert_sql(f"llm.{TABLE_NAME}", row)
            conn.execute(llm_sql)

        print(f"  INSERT done ({time.time() - t_insert:.1f}s), committing (triggers training)...")
        t_commit = time.time()
        conn.execute("COMMIT")
        commit_time = time.time() - t_commit
        print(f"  COMMIT done ({commit_time:.1f}s)")

        all_inserted.extend(tranche_rows)

        # --- UPDATES ---
        n_single = min(25, len(all_inserted))
        updates = generate_random_updates(all_inserted, n_single=n_single, n_batch=2)
        if updates:
            print(f"\n  Applying {len(updates)} updates...")
            # Apply to truth table first (auto-commit, default schema)
            for desc, llm_sql, truth_sql in updates:
                try:
                    conn.execute(truth_sql)
                except Exception as e:
                    print(f"    Truth UPDATE failed: {desc} — {e}")

            # Apply to LLM table in a transaction
            conn.execute("BEGIN TRANSACTION")
            for desc, llm_sql, truth_sql in updates:
                try:
                    conn.execute(llm_sql)
                    all_updates_log.append({
                        "tranche": tranche_idx + 1, "desc": desc,
                        "llm_sql": llm_sql, "truth_sql": truth_sql,
                    })
                except Exception as e:
                    print(f"    LLM UPDATE failed: {desc} — {e}")
                    all_updates_log.append({
                        "tranche": tranche_idx + 1, "desc": desc,
                        "llm_sql": llm_sql, "error": str(e),
                    })

            print(f"  Committing updates...")
            t_commit2 = time.time()
            conn.execute("COMMIT")
            print(f"  Update COMMIT done ({time.time() - t_commit2:.1f}s)")

        # --- EVALUATION ---
        print(f"\n  Evaluating (tranche {tranche_idx + 1}, {len(all_inserted)} total rows)...")

        query_log = open(out_dir / f"tranche_{tranche_idx + 1}_queries.jsonl", "w")

        count_result = eval_count(conn, tranche_idx + 1)
        pk_result = eval_row_lookups(conn, tranche_idx + 1, sample_size=eval_sample, log_file=query_log)
        complex_result = eval_complex_queries(conn, tranche_idx + 1, log_file=query_log)

        query_log.close()

        tranche_time = time.time() - t_start
        tranche_result = {
            "tranche": tranche_idx + 1,
            "rows_this_tranche": len(tranche_rows),
            "total_rows": len(all_inserted),
            "count": count_result,
            "row_recall": pk_result,
            "complex": complex_result,
            "commit_time": commit_time,
            "tranche_time": tranche_time,
        }

        with open(out_dir / f"tranche_{tranche_idx + 1}_results.json", "w") as f:
            json.dump(tranche_result, f, indent=2, default=str)

        forgetting_curve.append({
            "tranche": tranche_idx + 1,
            "total_rows": len(all_inserted),
            "row_recall": pk_result["overall_recall"],
            "llm_count": count_result["llm_count"],
            "truth_count": count_result["truth_count"],
        })

        print(f"\n  Tranche {tranche_idx + 1} complete in {tranche_time:.1f}s")
        print(f"  Overall PK recall so far: {pk_result['overall_recall']:.1%}")

    # --- FINAL SUMMARY ---
    total_time = time.time() - experiment_start
    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Total rows inserted: {len(all_inserted)}")
    print(f"Total updates applied: {len(all_updates_log)}")

    print(f"\nForgetting Curve:")
    print(f"  {'Tranche':>8} {'Rows':>8} {'Row Recall':>10} {'LLM Count':>10} {'Truth Count':>12}")
    print(f"  {'-'*52}")
    for fc in forgetting_curve:
        print(f"  {fc['tranche']:>8} {fc['total_rows']:>8} {fc['row_recall']:>9.1%} "
              f"{fc['llm_count']:>10} {fc['truth_count']:>12}")

    # Save summary
    summary = {
        "total_time": total_time,
        "total_rows": len(all_inserted),
        "total_updates": len(all_updates_log),
        "n_tranches": n_tranches,
        "eval_sample": eval_sample,
        "seed": seed,
        "forgetting_curve": forgetting_curve,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Save update log
    with open(out_dir / "all_updates.jsonl", "w") as f:
        for entry in all_updates_log:
            f.write(json.dumps(entry, default=str) + "\n")

    print(f"\nResults saved to {out_dir}/")
    conn.close()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Olympic dataset forgetting experiment")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", choices=["fast", "full"], default="fast",
                        help="fast=10K rows, full=entire dataset")
    parser.add_argument("--tranches", type=int, default=10)
    parser.add_argument("--eval-sample", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    max_rows = FULL_MODE_ROWS if args.mode == "full" else FAST_MODE_ROWS

    print(f"Olympic Forgetting Experiment")
    print(f"  Mode: {args.mode}, Rows: {max_rows or 'all'}, Tranches: {args.tranches}")
    print(f"  Eval sample: {args.eval_sample}, Seed: {args.seed}")
    print()

    run_experiment(
        port=args.port,
        max_rows=max_rows,
        n_tranches=args.tranches,
        eval_sample=args.eval_sample,
        seed=args.seed,
    )
