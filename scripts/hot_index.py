#!/usr/bin/env python3
"""Optional hot tier: copy a filtered subset into a second, smaller index and
query hot + full together, merging by distance.

S3 Vectors guidance is to divide vectors across indexes to improve per-index
query performance, and to merge split queries by distance with
returnDistance=true. This script does both.

  build  read the portable JSONL, keep records matching --eq/--gte filters,
         and load them into --hot-index with the same loader as the main load.
         Needs --create-index to create the index; without it a missing index
         is an error, so a typo does not create an empty index. --eq compares
         typed values: true/false is a boolean, 5 or 5.0 a number, anything
         else a string (write "5" in quotes to force a string).
  query  embed nothing; take a vector from --vector-json and run it against
         the hot index and the full index, then merge by distance.

Both indexes must share dimension, distance metric and embedding model, or
distances are not comparable. Keys are the same in both, so the merge
de-duplicates by key. After a re-embed with a new model or dimension, rebuild
the hot index from the new export before the pointer flips.

query --pointer reads the cold index name from the SSM pointer the nightly
job flips, so the full index never goes stale. --top-k is capped at 100: a
QueryVectors response holds up to 100 results per page and this script does
not follow nextToken. Results hold only the key and distance, so query sets
returnMetadata=false. A --filter-json query still needs s3vectors:GetVectors.

Example:
  python scripts/hot_index.py build --input export.jsonl --bucket amzn-s3-demo-vector-bucket \
      --hot-index hot-docs --create-index --dimension 1024 --eq tier=gold --gte updated_at=1767225600
  python scripts/hot_index.py query --bucket amzn-s3-demo-vector-bucket --index hot-docs \
      --pointer /vectors/docs/active --vector-json q.json --top-k 10
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import load_s3vectors as loader_mod
import s3v_common as c

log = logging.getLogger("hot_index")


def coerce_value(text: str) -> Any:
    """Type an --eq value the way JSON would: true/false -> bool, 5 -> int,
    5.0 -> float, "5" (quoted) -> str. Anything else stays a string."""
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        return text
    return v if isinstance(v, (bool, int, float, str)) else text


def _parse_pairs(pairs: list[str], numeric: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in pairs:
        k, sep, v = p.partition("=")
        if not sep:
            raise SystemExit(f"expected key=value, got {p!r}")
        if numeric:
            try:
                out[k] = float(v)
            except ValueError:
                raise SystemExit(f"--gte needs a number, got {p!r}") from None
        else:
            out[k] = coerce_value(v)
    return out


def _same(mv: Any, v: Any) -> bool:
    """Typed equality: a bool only equals a bool, a number a number (5 == 5.0),
    a string a string."""
    if isinstance(mv, bool) or isinstance(v, bool):
        return isinstance(mv, bool) and isinstance(v, bool) and mv == v
    if isinstance(mv, (int, float)) and isinstance(v, (int, float)):
        return mv == v
    return isinstance(mv, str) and isinstance(v, str) and mv == v


def matches(meta: dict[str, Any], eq: dict[str, Any], gte: dict[str, float]) -> bool:
    for k, v in eq.items():
        mv = meta.get(k)
        if isinstance(mv, list):
            if not any(_same(x, v) for x in mv):
                return False
        elif not _same(mv, v):
            return False
    for k, v in gte.items():
        mv = meta.get(k)
        if not isinstance(mv, (int, float)) or isinstance(mv, bool) or mv < v:
            return False
    return True


def filter_records(records: Iterable[tuple[int, Any]], eq, gte) -> Iterator[tuple[int, Any]]:
    """Keep records that match. Anything that is not an object (a truncated
    line, a JSON array) passes through unchanged so the loader rejects it with
    a reason instead of this filter crashing on it."""
    for lineno, rec in records:
        if not isinstance(rec, dict):
            yield lineno, rec
            continue
        meta = rec.get("metadata")
        if not isinstance(meta, dict):
            meta = {}  # a bad metadata value is rejected by the loader if the record is kept
        if matches(meta, eq, gte):
            yield lineno, rec


def merge_by_distance(result_lists: list[list[dict[str, Any]]], top_k: int, metric: str) -> list[dict[str, Any]]:
    """Merge QueryVectors results from several indexes. Lower distance is
    closer for both cosine and euclidean. Keeps the best hit per key."""
    if metric not in c.DISTANCE_METRICS:
        raise ValueError(metric)
    best: dict[str, dict[str, Any]] = {}
    for results in result_lists:
        for r in results:
            if "distance" not in r:
                raise ValueError("results need returnDistance=True to merge")
            cur = best.get(r["key"])
            if cur is None or r["distance"] < cur["distance"]:
                best[r["key"]] = r
    return sorted(best.values(), key=lambda r: r["distance"])[:top_k]


def check_top_k(top_k: int) -> int:
    if not 1 <= top_k <= c.MAX_QUERY_RESULTS_PER_PAGE:
        raise ValueError(f"top_k must be 1-{c.MAX_QUERY_RESULTS_PER_PAGE}: a QueryVectors response holds up to "
                         f"{c.MAX_QUERY_RESULTS_PER_PAGE} results per page and query_tiered reads one page")
    return top_k


def resolve_indexes(indexes: list[str], ssm=None, pointer: str | None = None) -> list[str]:
    """Hot index names from --index plus the cold index the pointer names."""
    out = list(indexes)
    if pointer:
        cold = c.read_pointer(ssm, pointer)
        if cold not in out:
            out.append(cold)
    if len(out) < 2:
        raise ValueError("need a hot index and a full index: give two --index, or --index plus --pointer")
    return out


def query_tiered(client, bucket: str, indexes: list[str], vector: list[float], top_k: int,
                 filter_: dict | None = None, return_metadata: bool = False) -> list[dict[str, Any]]:
    check_top_k(top_k)

    def one(idx: str):
        kw: dict[str, Any] = {"vectorBucketName": bucket, "indexName": idx, "topK": top_k,
                              "queryVector": {"float32": c.to_float32_list(vector)},
                              "returnDistance": True, "returnMetadata": return_metadata}
        if filter_:
            kw["filter"] = filter_
        resp = client.query_vectors(**kw)
        return resp["vectors"], resp["distanceMetric"]

    with ThreadPoolExecutor(max_workers=len(indexes)) as pool:
        outs = list(pool.map(one, indexes))
    metrics = {m for _, m in outs}
    if len(metrics) != 1:
        raise ValueError(f"indexes use different distance metrics: {metrics}")
    return merge_by_distance([v for v, _ in outs], top_k, metrics.pop())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", default=os.environ.get("AWS_REGION"))
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="load a filtered subset into the hot index")
    b.add_argument("--input", required=True)
    b.add_argument("--bucket", required=True)
    b.add_argument("--hot-index", required=True)
    b.add_argument("--create-index", action="store_true", help="create --hot-index if it does not exist")
    b.add_argument("--dimension", type=int, required=True)
    b.add_argument("--distance-metric", choices=c.DISTANCE_METRICS, default="cosine")
    b.add_argument("--non-filterable-key", action="append", default=[])
    b.add_argument("--eq", action="append", default=[], help="metadata key=value to keep (repeat = AND)")
    b.add_argument("--gte", action="append", default=[], help="numeric metadata key=min to keep")
    b.add_argument("--rejects", default="hot-rejects.jsonl")

    q = sub.add_parser("query", help="query hot and full indexes and merge by distance")
    q.add_argument("--bucket", required=True)
    q.add_argument("--index", action="append", default=[], help="repeat: hot index, and full index unless --pointer")
    q.add_argument("--pointer", help="SSM parameter naming the full index (the one reembed_nightly.py flips)")
    q.add_argument("--vector-json", required=True, help="file holding a JSON list of floats")
    q.add_argument("--top-k", type=int, default=10, help=f"1-{c.MAX_QUERY_RESULTS_PER_PAGE} (one QueryVectors page)")
    q.add_argument("--filter-json", help="S3 Vectors metadata filter as JSON")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = loader_mod.make_client(a.region)
    if a.cmd == "build":
        eq, gte = _parse_pairs(a.eq, False), _parse_pairs(a.gte, True)
        if not eq and not gte:
            sys.exit("give at least one --eq or --gte; a hot tier with every vector is just a copy")
        info = loader_mod.ensure_index(client, a.bucket, a.hot_index, a.dimension, a.distance_metric,
                                       a.non_filterable_key, create=a.create_index)
        if info["dimension"] != a.dimension:
            sys.exit(f"--dimension {a.dimension} != index dimension {info['dimension']}")
        nf = info.get("metadataConfiguration", {}).get("nonFilterableMetadataKeys", [])
        with c.open_private(a.rejects, "a") as rej:
            ld = loader_mod.Loader(client, a.bucket, a.hot_index, rejects_fh=rej)
            stats = loader_mod.load(filter_records(c.read_jsonl(a.input), eq, gte), ld, info["dimension"], nf,
                                    distance_metric=info.get("distanceMetric", "cosine"),
                                    index_mode=info.get("indexMode"))
        log.info("hot index %s: wrote %d, rejected %d", a.hot_index, stats.written, stats.rejected)
        return 1 if stats.rejected else 0

    try:
        check_top_k(a.top_k)
        ssm = None
        if a.pointer:
            import boto3
            ssm = boto3.client("ssm", region_name=a.region)
        indexes = resolve_indexes(a.index, ssm, a.pointer)
    except ValueError as e:
        sys.exit(str(e))
    with open(a.vector_json) as fh:
        vector = json.load(fh)
    flt = json.loads(a.filter_json) if a.filter_json else None
    for r in query_tiered(client, a.bucket, indexes, vector, a.top_k, flt):
        print(json.dumps({"key": r["key"], "distance": r["distance"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
