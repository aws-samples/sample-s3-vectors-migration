#!/usr/bin/env python3
"""Export a Pinecone serverless namespace to portable JSONL.

Pages IDs with Index.list (up to 100 per page), then Index.fetch by ID
(up to 1,000 per call) and writes one line per record:
  {"key": ..., "vector": [float32...], "metadata": {...}}

Reads PINECONE_API_KEY from the environment. Never pass the key on the
command line (it ends up in shell history and process listings), and do not
put it inline before the command; use `read -s PINECONE_API_KEY; export
PINECONE_API_KEY`.

The output is written to a temp file and renamed on success, so a crash never
leaves a partial export that looks complete. Records that fail validation
(NaN or non-numeric values) go to --rejects and the run continues. Exit codes:
0 complete, 1 some records rejected, 3 listed IDs that fetch did not return
(a gap; pass --allow-gaps if you expect deletes during the export).

Scope: Pinecone legacy vector indexes (the legacy Vectors API). Pinecone's
docs call these "legacy vector index" and say "New projects should use the
Documents API":
https://docs.pinecone.io/guides/legacy/vectors-api/list-vector-ids
Document indexes (Documents API) are out of scope.

list() only works on serverless indexes. Sparse-only records are skipped:
S3 Vectors stores dense float32 vectors only.

Example:
  read -s PINECONE_API_KEY; export PINECONE_API_KEY
  python scripts/export_pinecone.py \
      --index product-search --namespace en --out export.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import s3v_common as c

log = logging.getLogger("export_pinecone")

FETCH_BATCH = 100  # one list page; fetch accepts up to 1,000 IDs


@dataclass
class ExportStats:
    """Counts the iterator fills in as it runs."""
    missing: int = 0         # listed by list(), not returned by fetch()
    skipped_sparse: int = 0


def iter_records(index, namespace: str, prefix: str | None = None, page_limit: int = 100,
                 key_prefix: str = "", add_namespace: bool = False,
                 sleep=time.sleep, min_interval: float = 0.0,
                 stats: ExportStats | None = None) -> Iterator[tuple[str, list[float], dict[str, Any]]]:
    """Yield (key, values, metadata) for every dense record in a namespace."""
    stats = stats if stats is not None else ExportStats()
    for page in index.list(prefix=prefix, limit=page_limit, namespace=namespace):
        ids = [v.id for v in page.vectors]
        if not ids:
            continue
        fetched = index.fetch(ids=ids, namespace=namespace)
        got = fetched.vectors
        if len(got) != len(ids):
            # fetch silently omits IDs it cannot find (deleted between list and fetch).
            stats.missing += len(ids) - len(got)
        for vid in ids:
            vec = got.get(vid)
            if vec is None:
                continue
            values = list(vec.values or [])
            if not values:
                stats.skipped_sparse += 1
                continue
            meta = dict(vec.metadata or {})
            if add_namespace:
                meta["pinecone_namespace"] = namespace
            yield key_prefix + vid, values, meta
        if min_interval:
            sleep(min_interval)
    if stats.missing:
        log.warning("%d listed IDs were not returned by fetch", stats.missing)
    if stats.skipped_sparse:
        log.warning("skipped %d sparse-only records", stats.skipped_sparse)


def write_all(records: Iterable[tuple[str, list[float], dict[str, Any]]], out_path: str,
              rejects_path: str | None = None) -> tuple[int, int, int]:
    """Write records atomically. A record that fails validation (NaN, a
    non-numeric value) is written to rejects_path and skipped. Returns
    (written, dimension, rejected). A dimension mismatch aborts and leaves no
    output file."""
    n = dim = rejected = 0
    rej = None
    try:
        with c.atomic_private(out_path) as fh:
            for key, values, meta in records:
                try:
                    if dim and len(values) != dim:
                        raise c.DimensionMismatch(f"{key}: dimension {len(values)} != {dim}")
                    line_dim = len(values)
                    c.write_jsonl_record(fh, key, values, meta)
                except c.DimensionMismatch:
                    raise
                except c.RecordError as e:
                    rejected += 1
                    log.warning("reject %s: %s", key, e)
                    if rejects_path:
                        rej = rej or c.open_private(rejects_path, "a")
                        rej.write(json.dumps({"key": key, "reason": str(e)}) + "\n")
                    continue
                dim = dim or line_dim
                n += 1
    finally:
        if rej:
            rej.close()
    return n, dim, rejected


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, help="Pinecone index name")
    p.add_argument("--host", default="", help="index host; skips the describe call")
    p.add_argument("--namespace", default="", help="namespace to export (default namespace if omitted)")
    p.add_argument("--prefix", help="only IDs with this prefix")
    p.add_argument("--key-prefix", default="", help="prepend to every key, e.g. 'en#' when merging namespaces")
    p.add_argument("--add-namespace-metadata", action="store_true", help="add metadata pinecone_namespace=<ns>")
    p.add_argument("--out", required=True, help="output JSONL path")
    p.add_argument("--rejects", help="where records that fail validation are written (default <out>.rejects.jsonl)")
    p.add_argument("--allow-gaps", action="store_true",
                   help="exit 0 even if listed IDs were not returned by fetch (records deleted during the export)")
    p.add_argument("--min-interval", type=float, default=0.0, help="seconds to sleep between pages")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        sys.exit("set PINECONE_API_KEY")
    from pinecone import Pinecone

    pc = Pinecone(api_key=api_key)
    index = pc.index(a.index, host=a.host) if a.host else pc.index(a.index)
    stats = index.describe_index_stats()
    log.info("index dimension=%s total=%s", stats.dimension, stats.total_vector_count)
    stats_ = ExportStats()
    try:
        n, dim, rejected = write_all(
            iter_records(index, a.namespace, a.prefix, key_prefix=a.key_prefix,
                         add_namespace=a.add_namespace_metadata, min_interval=a.min_interval, stats=stats_),
            a.out, a.rejects or a.out + ".rejects.jsonl",
        )
    except c.RecordError as e:
        sys.exit(f"export failed, no output written: {e}")
    log.info("wrote %d records (dim=%d) to %s, %d rejected", n, dim, a.out, rejected)
    if rejected:
        return 1
    if stats_.missing and not a.allow_gaps:
        log.error("export has a gap: %d listed IDs were not fetched. Rerun, or pass --allow-gaps "
                  "if records were deleted during the export", stats_.missing)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
