#!/usr/bin/env python3
"""Batch-load a portable JSONL export into an S3 Vectors index.

Input lines: {"key": str, "vector": [float, ...], "metadata": {...}}

- Validates dimension, key length, metadata key count and byte sizes before
  sending, so bad records go to --rejects instead of failing a batch.
- Chunks by 500 vectors AND by estimated request bytes (20 MiB cap).
- Retries throttling (429) and 5xx with botocore adaptive retry. A 503, a 429
  or a request timeout that survives those retries backs off and halves the
  batch (PutVectors returns 503 when a batch exceeds current capacity).
- Bisects a batch that gets ValidationException to isolate the bad records,
  and aborts after --max-consecutive-rejects (default 20) single records in a
  row are rejected by the service with no successful write between them.
- Sends bad input lines (invalid JSON, a truncated last line, non-object
  records, string or ragged vectors, non-object metadata) to --rejects.
- Idempotent by key: PutVectors overwrites an existing key, so rerunning is
  safe. --checkpoint records the last input line written, bound to the input
  file (path, size, hash of the first 64 KiB), so a rerun resumes only on the
  same file.

Example:
  python scripts/load_s3vectors.py --input export.jsonl \
      --bucket amzn-s3-demo-vector-bucket --index docs-v1 --create-index --dimension 1024 \
      --distance-metric cosine --non-filterable-key text
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import s3v_common as c

log = logging.getLogger("load_s3vectors")


def make_client(region: str | None):
    import boto3
    from botocore.config import Config

    # adaptive mode adds client-side rate limiting on top of standard retry,
    # which treats TooManyRequestsException as throttling and retries 5xx.
    cfg = Config(retries={"mode": "adaptive", "total_max_attempts": 10})
    return boto3.client("s3vectors", region_name=region, config=cfg)


def _code(err: Exception) -> str:
    return getattr(err, "response", {}).get("Error", {}).get("Code", "")


@dataclass
class LoadStats:
    written: int = 0
    rejected: int = 0
    calls: int = 0
    splits: int = 0
    last_line: int = 0
    reject_reasons: list[str] = field(default_factory=list)


class SystematicRejectError(RuntimeError):
    """The service rejected N single records in a row with no successful write
    between them. That is a request-wide problem (wrong index, a rule the local
    validator misses), not N bad records; bisecting further only costs ~2n-1
    calls. Counted by this script's own classification (a single-record
    ValidationException), not by matching the service's message text."""


DEFAULT_MAX_CONSECUTIVE_REJECTS = 20
# PutVectors errors that can still surface after botocore's own retries.
RETRYABLE_CODES = ("ServiceUnavailableException", "TooManyRequestsException", "RequestTimeoutException")


class Loader:
    def __init__(self, client, bucket: str, index: str, *, rate: float = c.MAX_VECTORS_PER_SECOND,
                 max_unavailable_retries: int = 5, sleep=time.sleep, rejects_fh=None,
                 max_consecutive_rejects: int = DEFAULT_MAX_CONSECUTIVE_REJECTS):
        self.client, self.bucket, self.index = client, bucket, index
        self.limiter = c.RateLimiter(rate=rate, sleep=sleep)
        self.sleep = sleep
        self.max_unavailable_retries = max_unavailable_retries
        self.rejects_fh = rejects_fh
        self.max_consecutive_rejects = max_consecutive_rejects
        self._streak = 0
        self.stats = LoadStats()

    def _server_reject(self, item: dict[str, Any], err: Exception) -> None:
        msg = getattr(err, "response", {}).get("Error", {}).get("Message", str(err))
        self._reject(item, f"{item['key']}: {err}")
        self._streak += 1
        if self.max_consecutive_rejects and self._streak >= self.max_consecutive_rejects:
            raise SystematicRejectError(
                f"{self._streak} consecutive records rejected by the service with no successful write "
                f"between them, aborting. Last message: {msg}")

    def _reject(self, item_or_rec: dict[str, Any], reason: str) -> None:
        self.stats.rejected += 1
        if len(self.stats.reject_reasons) < 20:
            self.stats.reject_reasons.append(reason)
        log.warning("reject %s", reason)
        if self.rejects_fh is not None:
            key = item_or_rec.get("key") if isinstance(item_or_rec, dict) else None
            self.rejects_fh.write(json.dumps({"key": key, "reason": reason}) + "\n")

    def put_batch(self, batch: list[dict[str, Any]], attempt: int = 0) -> None:
        from botocore.exceptions import ClientError

        self.limiter.acquire(len(batch))
        try:
            self.stats.calls += 1
            self.client.put_vectors(vectorBucketName=self.bucket, indexName=self.index, vectors=batch)
            self.stats.written += len(batch)
            self._streak = 0
        except ClientError as err:
            code = _code(err)
            if code == "ValidationException":
                if len(batch) == 1:
                    self._server_reject(batch[0], err)
                    return
                self._split(batch, attempt)
            elif code in RETRYABLE_CODES:
                # Retries already exhausted inside botocore. Back off, then
                # shrink the batch. For ServiceUnavailableException the API
                # reference says a batch over current capacity is rejected with
                # it; TooManyRequestsException and RequestTimeoutException also
                # clear faster with a smaller batch and a pause.
                if attempt >= self.max_unavailable_retries:
                    raise
                self.sleep(min(30.0, 2.0 ** attempt))
                if len(batch) > 1:
                    self._split(batch, attempt + 1)
                else:
                    self.put_batch(batch, attempt + 1)
            else:
                raise

    def _split(self, batch: list[dict[str, Any]], attempt: int) -> None:
        self.stats.splits += 1
        mid = len(batch) // 2
        self.put_batch(batch[:mid], attempt)
        self.put_batch(batch[mid:], attempt)


def iter_valid_items(records: Iterable[tuple[int, dict[str, Any]]], dimension: int,
                     non_filterable: list[str], loader: Loader, start_after: int = 0, 
                     distance_metric: str | None = None, index_mode: str | None = None):
    for lineno, rec in records:
        if lineno <= start_after:
            continue
        try:
            item = c.validate_record(rec, dimension, non_filterable, distance_metric=distance_metric,
                                     index_mode=index_mode)
        except c.RecordError as e:
            loader._reject(rec, f"line {lineno}: {e}")
            continue
        item["_line"] = lineno
        yield item


def load(records, loader: Loader, dimension: int, non_filterable: list[str], *,
         max_count: int = c.MAX_VECTORS_PER_PUT, max_bytes: int = c.DEFAULT_TARGET_BYTES,
         start_after: int = 0, on_batch_done=None, distance_metric: str | None = None,
         index_mode: str | None = None) -> LoadStats:
    items = iter_valid_items(records, dimension, non_filterable, loader, start_after, distance_metric=distance_metric,
                             index_mode=index_mode)
    for batch in c.chunk_items(items, max_count=max_count, max_bytes=max_bytes):
        last = batch[-1].pop("_line")
        for it in batch:
            it.pop("_line", None)
        loader.put_batch(batch)
        loader.stats.last_line = last
        if on_batch_done:
            on_batch_done(last)
    return loader.stats


def ensure_index(client, bucket: str, index: str, dimension: int, metric: str, non_filterable: list[str],
                 create: bool = True) -> dict:
    """Return GetIndex output. If the index is missing, create it when
    ``create`` is true; otherwise exit with a message (a typo must not
    create an empty index)."""
    from botocore.exceptions import ClientError

    try:
        return client.get_index(vectorBucketName=bucket, indexName=index)["index"]
    except ClientError as err:
        if _code(err) != "NotFoundException":
            raise
        if not create:
            sys.exit(f"index {index!r} does not exist in {bucket!r}; pass --create-index to create it")
    kwargs: dict[str, Any] = {
        "vectorBucketName": bucket, "indexName": c.check_index_name(index),
        "dataType": "float32", "dimension": dimension, "distanceMetric": metric,
    }
    if non_filterable:
        kwargs["metadataConfiguration"] = {"nonFilterableMetadataKeys": non_filterable}
    client.create_index(**kwargs)
    log.info("created index %s/%s dim=%d metric=%s non-filterable=%s", bucket, index, dimension, metric, non_filterable)
    return client.get_index(vectorBucketName=bucket, indexName=index)["index"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="portable JSONL from export_pinecone.py or export_pgvector.py")
    p.add_argument("--bucket", required=True, help="vector bucket name")
    p.add_argument("--index", required=True, help="vector index name")
    p.add_argument("--region", default=os.environ.get("AWS_REGION"))
    p.add_argument("--create-index", action="store_true", help="create the index if it does not exist")
    p.add_argument("--dimension", type=int, help="required with --create-index; otherwise read from GetIndex")
    p.add_argument("--distance-metric", choices=c.DISTANCE_METRICS, default="cosine")
    p.add_argument("--non-filterable-key", action="append", default=[],
                   help="metadata key that is stored but not filterable (repeat, max 10). Put text chunks here.")
    p.add_argument("--batch-size", type=int, default=c.MAX_VECTORS_PER_PUT, help="max vectors per PutVectors call (<=500)")
    p.add_argument("--max-request-mib", type=float, default=c.DEFAULT_TARGET_BYTES / 2**20,
                   help="byte budget per call, under the 20 MiB cap (default 18)")
    p.add_argument("--max-vectors-per-second", type=float, default=c.MAX_VECTORS_PER_SECOND,
                   help="client-side rate limit; the per-index ceiling is 2,500 (0 disables)")
    p.add_argument("--checkpoint", help="file holding the last input line written, bound to --input; resume from it")
    p.add_argument("--rejects", default="rejects.jsonl", help="where invalid records are written")
    p.add_argument("--max-consecutive-rejects", type=int, default=DEFAULT_MAX_CONSECUTIVE_REJECTS,
                   help="abort after this many single records in a row are rejected by the service with no successful "
                        "write between them (0 disables)")
    p.add_argument("--index-mode", choices=c.INDEX_MODES, default=None,
                   help="metadata limits to apply in --dry-run, which makes no AWS calls (default CLASSIC). "
                        "Without --dry-run the mode is read from GetIndex.")
    p.add_argument("--dry-run", action="store_true", help="validate and chunk only; no AWS calls")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    if len(a.non_filterable_key) > c.MAX_NON_FILTERABLE_KEYS:
        sys.exit(f"at most {c.MAX_NON_FILTERABLE_KEYS} non-filterable keys per index")
    long_keys = [k for k in a.non_filterable_key if len(k) > c.MAX_NON_FILTERABLE_KEY_NAME]
    if long_keys:
        sys.exit(f"non-filterable key names must be at most {c.MAX_NON_FILTERABLE_KEY_NAME} characters: {long_keys}")
    max_bytes = int(a.max_request_mib * 2**20)
    if max_bytes > c.MAX_REQUEST_BYTES:
        sys.exit("--max-request-mib must be <= 20")

    start_after = 0
    if a.checkpoint and os.path.exists(a.checkpoint):
        try:
            start_after = c.read_checkpoint(a.checkpoint, a.input)
        except ValueError as e:
            sys.exit(str(e))
        log.info("resuming after input line %d", start_after)

    def save_checkpoint(line: int) -> None:
        if a.checkpoint:
            c.write_checkpoint(a.checkpoint, a.input, line)

    with c.open_private(a.rejects, "a") as rej:
        if a.dry_run:
            if not a.dimension:
                sys.exit("--dry-run needs --dimension")
            loader = Loader(client=None, bucket=a.bucket, index=a.index, rate=0, rejects_fh=rej)
            batches = 0
            items = iter_valid_items(c.read_jsonl(a.input), a.dimension, a.non_filterable_key, loader, start_after,
                                     distance_metric=a.distance_metric, index_mode=a.index_mode)
            for batch in c.chunk_items(items, max_count=a.batch_size, max_bytes=max_bytes):
                batches += 1
                loader.stats.written += len(batch)
            log.info("dry run: %d valid in %d batches, %d rejected", loader.stats.written, batches, loader.stats.rejected)
            return 1 if loader.stats.rejected else 0

        client = make_client(a.region)
        if a.create_index:
            if not a.dimension:
                sys.exit("--create-index needs --dimension")
            info = ensure_index(client, a.bucket, a.index, a.dimension, a.distance_metric, a.non_filterable_key)
        else:
            info = client.get_index(vectorBucketName=a.bucket, indexName=a.index)["index"]
        dimension = info["dimension"]
        distance_metric = info.get("distanceMetric", "cosine")  # Get metric for zero-vector validation
        nf = info.get("metadataConfiguration", {}).get("nonFilterableMetadataKeys", [])
        index_mode = c.resolve_index_mode(info.get("indexMode"))  # absent -> CLASSIC limits
        log.info("index mode %s: filterable metadata limit %d bytes, total %d bytes", index_mode,
                 c.METADATA_LIMITS[index_mode]["filterable"], c.METADATA_LIMITS[index_mode]["total"])
        if a.dimension and a.dimension != dimension:
            sys.exit(f"--dimension {a.dimension} != index dimension {dimension}")
        if set(a.non_filterable_key) - set(nf):
            log.warning("index non-filterable keys are %s; %s will count as filterable (%d byte limit)",
                        nf, sorted(set(a.non_filterable_key) - set(nf)),
                        c.METADATA_LIMITS[index_mode]["filterable"])

        loader = Loader(client, a.bucket, a.index, rate=a.max_vectors_per_second, rejects_fh=rej,
                        max_consecutive_rejects=a.max_consecutive_rejects)
        t0 = time.monotonic()
        try:
            stats = load(c.read_jsonl(a.input), loader, dimension, nf, max_count=a.batch_size,
                         max_bytes=max_bytes, start_after=start_after, on_batch_done=save_checkpoint,
                         distance_metric=distance_metric, index_mode=index_mode)
        except SystematicRejectError as e:
            log.error("%s", e)
            return 2
        dt = time.monotonic() - t0
        log.info("wrote %d vectors in %d calls (%d splits), %d rejected, %.1fs",
                 stats.written, stats.calls, stats.splits, stats.rejected, dt)
    return 1 if stats.rejected else 0


if __name__ == "__main__":
    sys.exit(main())
