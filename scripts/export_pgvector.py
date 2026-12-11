#!/usr/bin/env python3
"""Export a pgvector table to portable JSONL with a server-side cursor.

  {"key": ..., "vector": [float32...], "metadata": {...}}

Reads the connection string from PG_DSN (never on the command line). The DSN
must set sslmode to require, verify-ca or verify-full, or pass --allow-insecure.
Table and column names are quoted with psycopg.sql.Identifier. --table takes
table, schema.table or db.schema.table (no dots inside a name). The
connection is read-only (conn.read_only = True), so a --where that tries to
write fails. A read-only connection does not stop --where from reading other
tables the role can see, so use a role that can read only the exported table.

The output is written to a temp file and renamed on success. A row that fails
validation (NaN in the vector, NULL vector, NULL id, bad JSONB) goes to
--rejects and the export continues; the exit code is 1 if any row was rejected.

Metadata comes from --metadata-column (repeat) and/or a JSONB column
(--jsonb-column) whose top-level keys are merged in. Nulls are dropped and
nested objects are JSON-encoded to strings, because S3 Vectors metadata
supports string, number, boolean and list values.

halfvec columns: pass --cast-vector to select embedding::vector.

Example:
  read -s PG_DSN; export PG_DSN   # postgresql://app@db/app?sslmode=verify-full
  python scripts/export_pgvector.py \
      --table documents --id-column id --vector-column embedding \
      --metadata-column source --metadata-column title --jsonb-column attrs \
      --out export.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import s3v_common as c

log = logging.getLogger("export_pgvector")


def build_query(table: str, id_col: str, vec_col: str, meta_cols: Sequence[str],
                jsonb_col: str | None, where: str | None, cast_vector: bool):
    from psycopg import sql

    parts = table.split(".")
    if not 1 <= len(parts) <= 3 or not all(parts):
        raise ValueError(f"--table must be table, schema.table or db.schema.table, got {table!r}")
    tbl = sql.Identifier(*parts)
    vec = sql.SQL("{}::vector").format(sql.Identifier(vec_col)) if cast_vector else sql.Identifier(vec_col)
    cols = [sql.Identifier(id_col), vec] + [sql.Identifier(m) for m in meta_cols]
    if jsonb_col:
        cols.append(sql.Identifier(jsonb_col))
    q = sql.SQL("SELECT {} FROM {}").format(sql.SQL(", ").join(cols), tbl)
    if where:
        # Operator-supplied filter, e.g. "tenant_id = 42". Not user input.
        q = q + sql.SQL(" WHERE ") + sql.SQL(where)
    return q + sql.SQL(" ORDER BY {}").format(sql.Identifier(id_col))


def vector_values(v: Any) -> list[float]:
    """pgvector-python returns a Vector (to_list) or a numpy array depending on version."""
    if v is None:
        raise c.RecordError("NULL vector")
    if hasattr(v, "to_list"):
        return v.to_list()
    return list(v)


def _plain(val: Any) -> Any:
    """Turn a database value into one JSON can hold, element by element for
    arrays and objects: dates and times become ISO-8601 strings, Decimal and
    UUID become strings."""
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, (list, tuple)):
        return [_plain(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _plain(x) for k, x in val.items()}
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def row_to_record(row: Sequence[Any], meta_cols: Sequence[str], has_jsonb: bool,
                  key_prefix: str = "") -> tuple[str, list[float], dict[str, Any]]:
    if row[0] is None:
        raise c.RecordError("NULL id")
    key = key_prefix + str(row[0])
    values = vector_values(row[1])
    meta: dict[str, Any] = {}
    i = 2
    for name in meta_cols:
        meta[name] = _plain(row[i])
        i += 1
    if has_jsonb and row[i]:
        if not isinstance(row[i], dict):
            raise c.RecordError(f"{key}: --jsonb-column value is not a JSON object")
        for k, v in dict(row[i]).items():
            meta.setdefault(k, _plain(v))
    return key, values, meta


def iter_rows(conn, query, itersize: int) -> Iterator[Sequence[Any]]:
    with conn.cursor(name="s3v_export") as cur:  # named cursor = server-side
        cur.itersize = itersize
        cur.execute(query)
        yield from cur


def write_all(rows: Iterable[Sequence[Any]], meta_cols, has_jsonb, out_path, key_prefix="",
              rejects_path: str | None = None) -> tuple[int, int, int]:
    """Write rows atomically. A bad row goes to rejects_path and is skipped.
    Returns (written, dimension, rejected). A dimension mismatch aborts and
    leaves no output file."""
    n = dim = rejected = 0
    rej = None
    try:
        with c.atomic_private(out_path) as fh:
            for row in rows:
                try:
                    key, values, meta = row_to_record(row, meta_cols, has_jsonb, key_prefix)
                    if dim and len(values) != dim:
                        raise c.DimensionMismatch(f"{key}: dimension {len(values)} != {dim}")
                    c.write_jsonl_record(fh, key, values, meta)
                except c.DimensionMismatch:
                    raise
                except c.RecordError as e:
                    rejected += 1
                    label = key_prefix + str(row[0])
                    log.warning("reject %s: %s", label, e)
                    if rejects_path:
                        rej = rej or c.open_private(rejects_path, "a")
                        rej.write(json.dumps({"key": label, "reason": str(e)}) + "\n")
                    continue
                dim = dim or len(values)
                n += 1
                if n % 100_000 == 0:
                    log.info("%d rows", n)
    finally:
        if rej:
            rej.close()
    return n, dim, rejected


TLS_MODES = ("require", "verify-ca", "verify-full")


def check_tls(dsn: str, allow_insecure: bool = False) -> str | None:
    """Refuse a DSN that does not ask for TLS. With no sslmode, libpq tries TLS
    first and falls back to plain text (``prefer``), which a network attacker
    can force. Returns the effective sslmode. ``allow_insecure`` turns the
    refusal into a warning."""
    from psycopg.conninfo import conninfo_to_dict

    mode = conninfo_to_dict(dsn).get("sslmode") or os.environ.get("PGSSLMODE")
    if mode in TLS_MODES:
        return mode
    msg = (f"PG_DSN sslmode is {mode or 'not set (libpq default: prefer)'}; use sslmode=verify-full "
           "(or require or verify-ca) so the export travels over TLS")
    if not allow_insecure:
        raise ValueError(msg + ", or pass --allow-insecure")
    log.warning("%s", msg)
    return mode


def connect_read_only(dsn: str):
    """Open a connection that cannot write. read_only must be set before the
    first statement (register_vector runs one), so it comes first."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(dsn)
    conn.read_only = True
    register_vector(conn)
    return conn


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="table or schema.table")
    p.add_argument("--id-column", default="id")
    p.add_argument("--vector-column", default="embedding")
    p.add_argument("--metadata-column", action="append", default=[])
    p.add_argument("--jsonb-column", help="JSONB column whose keys become metadata")
    p.add_argument("--where", help="SQL predicate appended as WHERE, as written. Only pass text you wrote yourself; never pass user input")
    p.add_argument("--allow-insecure", action="store_true",
                   help="export even if PG_DSN does not set sslmode to require, verify-ca or verify-full")
    p.add_argument("--cast-vector", action="store_true", help="select <col>::vector (for halfvec)")
    p.add_argument("--key-prefix", default="")
    p.add_argument("--itersize", type=int, default=2000, help="rows fetched per round trip")
    p.add_argument("--out", required=True)
    p.add_argument("--rejects", help="where rejected rows are written (default <out>.rejects.jsonl)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    dsn = os.environ.get("PG_DSN")
    if not dsn:
        sys.exit("set PG_DSN")
    try:
        q = build_query(a.table, a.id_column, a.vector_column, a.metadata_column, a.jsonb_column, a.where,
                        a.cast_vector)
        check_tls(dsn, a.allow_insecure)
    except ValueError as e:
        sys.exit(str(e))
    with connect_read_only(dsn) as conn:
        try:
            n, dim, rejected = write_all(iter_rows(conn, q, a.itersize), a.metadata_column, bool(a.jsonb_column),
                                         a.out, a.key_prefix, a.rejects or a.out + ".rejects.jsonl")
        except c.RecordError as e:
            sys.exit(f"export failed, no output written: {e}")
    log.info("wrote %d records (dim=%d) to %s, %d rejected", n, dim, a.out, rejected)
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
