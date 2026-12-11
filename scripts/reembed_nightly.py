#!/usr/bin/env python3
"""Nightly re-embed: build a new dated index, validate it, flip the pointer,
and expire old indexes after a grace period.

S3 Vectors cannot rename an index or change its dimension, metric, or
non-filterable keys after creation, so every re-embed writes a fresh index
and the app finds it through an SSM parameter (the pointer).

Steps
  1. Read the pointer -> current index. GetIndex for its config.
  2. CreateIndex <prefix>-<YYYYMMDDHHMM> with the same metric, non-filterable
     keys and full-text (textSearchConfigurations) settings. Dimension comes
     from --dimension, default the current index's, and is resolved from
     GetIndex before the embedder is built. CreateIndex has no indexMode
     parameter, so the new index takes the bucket default: the job reads the
     mode back, tries UpdateIndexMode to match an ENHANCED source, and
     validates against the limits of the mode the new index actually has.
  3. ListVectors on the current index with returnMetadata=true, embed
     metadata[--text-key] with Bedrock, PutVectors into the new index.
  4. Validate: nothing written is a failure (an empty source is never flipped
     to); key count in the new index equals vectors written (GetIndex has no
     count, so this pages ListVectors keys-only), then a self-query on
     sampled keys must return the key itself in the top results.
  5. Count the source keys again and log any drift: vectors written to the
     source during the run are not in the new index (summary: source_drift).
  6. Re-read the pointer; if it no longer holds the value read in step 1
     (a manual rollback, or another run that flipped first), stop without
     flipping. Then PutParameter Overwrite=true. SSM has no conditional
     write, so this narrows the window and does not close it.
  7. Delete indexes under the prefix whose creationTime is older than
     --grace-days, keeping at least --keep, and never the current or
     previous target. The clock starts at creation, not at supersession. A
     delete that fails is logged and listed as delete_failed; the flip stands
     and the exit code stays 0.

  --rollback sets the pointer back to the last different value in its
  history (one step). --rollback-to INDEX sets it to a named index. Both log
  the target's dimension and warn if it differs from the current index's.
  Pause the schedule after either, or the next run flips forward again.

  If anything fails before the flip (including SystematicRejectError from the
  loader), the new index is deleted, the pointer stays unchanged and the job
  exits non-zero (1 validation failure, 2 systematic rejects).

  The second index (hot_index.py, named hot-<prefix>) is not rebuilt here. If --dimension or
  --model-id changes, rebuild it in the same run window.

Embedding model: Titan Text Embeddings V2 only (amazon.titan-embed-text-v2:0).
Any other --model-id is rejected before an AWS call.
IAM: s3vectors:GetIndex, CreateIndex, UpdateIndexMode, ListVectors, GetVectors,
PutVectors, QueryVectors, DeleteIndex (index ARNs) and s3vectors:ListIndexes
(vector bucket ARN); ssm:GetParameter, PutParameter, GetParameterHistory;
bedrock:InvokeModel. Ready-to-paste policies are in the README "IAM" section.

Example (cron or EventBridge Scheduler):
  python scripts/reembed_nightly.py --bucket amzn-s3-demo-vector-bucket --prefix docs \
      --pointer /vectors/docs/active --text-key text --grace-days 3 --keep 2
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import random
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import load_s3vectors as loader_mod
import s3v_common as c

log = logging.getLogger("reembed_nightly")

Embedder = Callable[[Sequence[str]], list[list[float] | None]]
TITAN_V2 = "amazon.titan-embed-text-v2:0"
TITAN_V2_DIMENSIONS = (1024, 512, 256)


class ValidationFailed(RuntimeError):
    pass


def bedrock_embedder(client, model_id: str, dimensions: int | None, workers: int = 8) -> Embedder:
    """Titan Text Embeddings V2 only: one text per InvokeModel call. The request
    body (inputText, normalize, dimensions) and the response key (embedding)
    are Titan's; other Bedrock embedding models need their own embedder.

    A text Bedrock refuses with ValidationException (for example one over the
    model's input limit) gives None in that position. The re-embed counts it
    with the vectors that lack text, and --max-missing-text decides."""
    if model_id != TITAN_V2:
        raise ValueError(f"re-embed supports only {TITAN_V2}, got {model_id!r}; "
                         "replace bedrock_embedder to use another model")
    if dimensions is not None and dimensions not in TITAN_V2_DIMENSIONS:
        raise ValueError(f"Titan V2 returns {', '.join(map(str, TITAN_V2_DIMENSIONS))} dimensions, "
                         f"not {dimensions}; the index dimension must be one of them")

    from botocore.exceptions import ClientError

    def one(text: str) -> list[float] | None:
        body: dict[str, Any] = {"inputText": text, "normalize": True}
        if dimensions:
            body["dimensions"] = dimensions
        try:
            resp = client.invoke_model(modelId=model_id, body=json.dumps(body),
                                       contentType="application/json", accept="application/json")
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") == "ValidationException":
                return None  # for example text over the model's input limit; the caller counts it
            raise
        return json.loads(resp["body"].read())["embedding"]

    def embed(texts: Sequence[str]) -> list[list[float] | None]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, texts))

    return embed


def new_index_name(prefix: str, now: dt.datetime) -> str:
    return c.check_index_name(f"{prefix}-{now.strftime('%Y%m%d%H%M')}")


def iter_source(s3v, bucket: str, index: str) -> Iterator[list[dict[str, Any]]]:
    pages = s3v.get_paginator("list_vectors").paginate(
        vectorBucketName=bucket, indexName=index, returnMetadata=True, returnData=False,
        PaginationConfig={"PageSize": 500},
    )
    for page in pages:
        if page["vectors"]:
            yield page["vectors"]


def count_keys(s3v, bucket: str, index: str) -> int:
    pages = s3v.get_paginator("list_vectors").paginate(
        vectorBucketName=bucket, indexName=index, PaginationConfig={"PageSize": 1000})
    return sum(len(p["vectors"]) for p in pages)


def reembed(s3v, embed: Embedder, bucket: str, source: str, target: str, text_key: str,
            dimension: int, non_filterable: list[str], loader: loader_mod.Loader,
            sample_size: int = 20, rng: random.Random | None = None,
            index_mode: str | None = None) -> dict[str, Any]:
    # Seeded on purpose: a reproducible self-query sample. Not used for secrets.
    rng = rng or random.Random(0)  # nosec B311
    missing_text = embed_failed = 0
    sample: list[tuple[str, list[float]]] = []
    seen = 0

    def items() -> Iterator[tuple[int, dict[str, Any]]]:
        nonlocal missing_text, embed_failed, seen
        for page in iter_source(s3v, bucket, source):
            texts, metas = [], []
            for v in page:
                meta = v.get("metadata") or {}
                text = meta.get(text_key)
                if not isinstance(text, str) or not text:
                    missing_text += 1
                    continue
                texts.append(text)
                metas.append((v["key"], meta))
            if not texts:
                continue
            for (key, meta), vec in zip(metas, embed(texts)):
                if vec is None:
                    missing_text += 1
                    embed_failed += 1
                    log.warning("Bedrock refused the text of %s; it is left out of the new index", key)
                    continue
                if len(vec) != dimension:
                    # Fail on the first page instead of embedding the whole corpus first.
                    raise ValidationFailed(
                        f"embedder returned {len(vec)} dimensions for {key}, index needs {dimension}")
                seen += 1
                # Reservoir sample for the post-load self-query check.
                if len(sample) < sample_size:
                    sample.append((key, vec))
                else:
                    j = rng.randrange(seen)
                    if j < sample_size:
                        sample[j] = (key, vec)
                yield seen, {"key": key, "vector": vec, "metadata": meta}

    stats = loader_mod.load(items(), loader, dimension, non_filterable, index_mode=index_mode)
    return {"written": stats.written, "rejected": stats.rejected, "missing_text": missing_text,
            "embed_failed": embed_failed, "sample": sample}


def validate(s3v, bucket: str, target: str, expected: int, sample: list[tuple[str, list[float]]],
             top_k: int = 5, min_hit_rate: float = 0.9) -> dict[str, Any]:
    got = count_keys(s3v, bucket, target)
    if got != expected:
        raise ValidationFailed(f"{target}: {got} keys listed, expected {expected}")
    hits = 0
    for key, vec in sample:
        resp = s3v.query_vectors(vectorBucketName=bucket, indexName=target, topK=top_k,
                                 queryVector={"float32": c.to_float32_list(vec)})
        if key in {r["key"] for r in resp["vectors"]}:
            hits += 1
    rate = hits / len(sample) if sample else 1.0
    if rate < min_hit_rate:
        raise ValidationFailed(f"{target}: self-query hit rate {rate:.2f} < {min_hit_rate}")
    return {"count": got, "self_query_hit_rate": rate}


def plan_retention(indexes: list[dict[str, Any]], prefix: str, protect: set[str], now: dt.datetime,
                   grace_days: float, keep: int) -> list[str]:
    """Return index names to delete. Only names <prefix>-<12 digits> are
    considered; the newest `keep`, anything younger than grace_days, and
    everything in `protect` survive."""
    ours = []
    for ix in indexes:
        name = ix["indexName"]
        stamp = name[len(prefix) + 1:]
        if name.startswith(prefix + "-") and len(stamp) == 12 and stamp.isdigit():
            ours.append(ix)
    ours.sort(key=lambda ix: ix["creationTime"], reverse=True)
    cutoff = now - dt.timedelta(days=grace_days)
    doomed = []
    for i, ix in enumerate(ours):
        if i < keep or ix["indexName"] in protect or ix["creationTime"] > cutoff:
            continue
        doomed.append(ix["indexName"])
    return doomed


def list_indexes(s3v, bucket: str, prefix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in s3v.get_paginator("list_indexes").paginate(vectorBucketName=bucket, prefix=prefix):
        out.extend(page["indexes"])
    return out


def previous_target(ssm, pointer: str) -> str | None:
    hist = c.pointer_history(ssm, pointer)
    if not hist:
        return None
    current = hist[-1]
    for v in reversed(hist[:-1]):
        if v != current:
            return v
    return None


def rollback(ssm, s3v, bucket: str, pointer: str, to: str | None = None) -> str:
    """Point back at `to`, or at the last value that differs from the current
    one. That is one step: rollback writes a new version, so on history
    [A, B, A] a second plain rollback returns to B. Use `to` to pick the
    target explicitly."""
    prev = c.check_index_name(to) if to else previous_target(ssm, pointer)
    if prev is None:
        raise SystemExit("no previous pointer value to roll back to")
    target = s3v.get_index(vectorBucketName=bucket, indexName=prev)["index"]  # NotFoundException if expired
    _warn_if_dimension_differs(s3v, bucket, c.read_pointer(ssm, pointer), prev, target)
    c.write_pointer(ssm, pointer, prev)
    return prev


def _warn_if_dimension_differs(s3v, bucket: str, current: str, target_name: str, target: dict[str, Any]) -> None:
    """Query-side embedders must produce the target's dimension. Say so when it
    differs from the index being rolled back from."""
    from botocore.exceptions import ClientError

    try:
        now = s3v.get_index(vectorBucketName=bucket, indexName=current)["index"]
    except ClientError:
        return  # the current index is gone; nothing to compare
    log.info("%s has dimension %d", target_name, target["dimension"])
    if now["dimension"] != target["dimension"]:
        log.warning("%s has dimension %d but %s has %d: roll the query-side embedder back to match, or queries "
                    "fail until you do", target_name, target["dimension"], current, now["dimension"])


def _discard(s3v, bucket: str, target: str) -> None:
    try:
        s3v.delete_index(vectorBucketName=bucket, indexName=target)
        log.warning("deleted %s after a failed run", target)
    except Exception as e:  # noqa: BLE001  keep the original error as the one that surfaces
        log.error("could not delete %s after a failed run, delete it by hand: %s", target, e)


def match_index_mode(s3v, bucket: str, target: str, want: str) -> str:
    """Read the new index's mode back. CreateIndex has no indexMode parameter,
    so it took the bucket default. If the source is ENHANCED and the new index
    is not, switch it. Returns the mode the new index has, which is the one to
    validate against."""
    from botocore.exceptions import ClientError

    got = c.resolve_index_mode(s3v.get_index(vectorBucketName=bucket, indexName=target)["index"].get("indexMode"))
    if got != want and want == "ENHANCED":
        try:
            s3v.update_index_mode(vectorBucketName=bucket, indexName=target, indexMode="ENHANCED")
            got = c.resolve_index_mode(
                s3v.get_index(vectorBucketName=bucket, indexName=target)["index"].get("indexMode"))
        except ClientError as e:
            log.warning("could not switch %s to ENHANCED: %s", target, e)
    if got != want:
        log.warning("%s is %s but the source is %s; validating against %s limits", target, got, want, got)
    return got


def metadata_configuration(info: dict[str, Any]) -> dict[str, Any]:
    """Copy non-filterable keys and full-text settings (key and language; the
    analyzer status is output only) from a GetIndex result."""
    cfg = info.get("metadataConfiguration") or {}
    out: dict[str, Any] = {}
    if cfg.get("nonFilterableMetadataKeys"):
        out["nonFilterableMetadataKeys"] = list(cfg["nonFilterableMetadataKeys"])
    ts = [{k: t[k] for k in ("metadataKey", "language") if k in t} for t in cfg.get("textSearchConfigurations") or []]
    if ts:
        out["textSearchConfigurations"] = ts
    return out


def run(*, s3v, ssm, embed_factory: Callable[[int], Embedder], bucket: str, prefix: str, pointer: str,
        text_key: str, dimension: int | None, grace_days: float, keep: int, now: dt.datetime,
        max_missing_text: int = 0, delete: bool = True, sleep=None) -> dict[str, Any]:
    current = c.read_pointer(ssm, pointer)
    info = s3v.get_index(vectorBucketName=bucket, indexName=current)["index"]
    dim = dimension or info["dimension"]
    embed = embed_factory(dim)  # the embedder must produce the dimension the new index gets
    cfg = metadata_configuration(info)
    nf = cfg.get("nonFilterableMetadataKeys", [])
    target = new_index_name(prefix, now)
    if target == current:
        raise SystemExit(f"{target} is already active; refusing to overwrite")

    kwargs: dict[str, Any] = {"vectorBucketName": bucket, "indexName": target, "dataType": "float32",
                              "dimension": dim, "distanceMetric": info["distanceMetric"]}
    if cfg:
        kwargs["metadataConfiguration"] = cfg
    enc = info.get("encryptionConfiguration") or {}
    if enc.get("sseType") == "aws:kms" and enc.get("kmsKeyArn"):
        # Keep a per-index customer managed key; otherwise the new index
        # silently falls back to the bucket's encryption setting.
        kwargs["encryptionConfiguration"] = {"sseType": "aws:kms", "kmsKeyArn": enc["kmsKeyArn"]}
    s3v.create_index(**kwargs)
    log.info("created %s (dim=%d metric=%s) from %s", target, dim, info["distanceMetric"], current)

    try:
        mode = match_index_mode(s3v, bucket, target, c.resolve_index_mode(info.get("indexMode")))
        ld_kwargs = {"sleep": sleep} if sleep else {}
        loader = loader_mod.Loader(s3v, bucket, target, **ld_kwargs)
        result = reembed(s3v, embed, bucket, current, target, text_key, dim, nf, loader, index_mode=mode)
        if result["rejected"] or result["missing_text"] > max_missing_text:
            raise ValidationFailed(
                f"{target}: {result['rejected']} rejected, {result['missing_text']} without '{text_key}'; "
                "pointer unchanged")
        if result["written"] == 0:
            raise ValidationFailed(f"{target}: nothing was written (is {current} empty?); pointer unchanged")
        check = validate(s3v, bucket, target, result["written"], result["sample"])
        now_value = c.read_pointer(ssm, pointer)
        if now_value != current:
            raise ValidationFailed(
                f"pointer {pointer} changed from {current} to {now_value} during the run "
                "(a manual rollback?); not flipping")
        # Writes to the source during a long run are not in the new index. Count
        # again before the flip so the drift is visible. A late write is picked
        # up by the next run; pause writes if you need an exact copy.
        expected = result["written"] + result["missing_text"]
        drift = count_keys(s3v, bucket, current) - expected
        if drift:
            log.warning("%s changed by %+d vectors while the run was in progress; the new index has the "
                        "vectors that existed when each page was read", current, drift)
    except BaseException:
        _discard(s3v, bucket, target)  # pointer is unchanged; do not leave an orphan index
        raise
    version = c.write_pointer(ssm, pointer, target)
    log.info("pointer %s -> %s (version %d)", pointer, target, version)

    doomed = plan_retention(list_indexes(s3v, bucket, prefix), prefix, {target, current}, now, grace_days, keep)
    deleted: list[str] = []
    delete_failed: list[str] = []
    for name in doomed:
        if delete:
            try:
                s3v.delete_index(vectorBucketName=bucket, indexName=name)
            except Exception as e:  # noqa: BLE001  the flip already happened; keep going and report
                log.error("could not delete %s, delete it by hand: %s", name, e)
                delete_failed.append(name)
                continue
        deleted.append(name)
        log.info("%s %s", "deleted" if delete else "would delete", name)
    return {"previous": current, "active": target, "written": result["written"], "index_mode": mode,
            "source_drift": drift, **check, "deleted": deleted, "delete_failed": delete_failed}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", required=True, help="index name prefix; new index is <prefix>-YYYYMMDDHHMM")
    p.add_argument("--pointer", default="/vectors/docs/active", help="SSM String parameter holding the active index")
    p.add_argument("--text-key", default="text", help="metadata key holding the text to embed")
    p.add_argument("--model-id", default=TITAN_V2,
                   help="Titan Text Embeddings V2 only; other IDs are rejected (replace bedrock_embedder to use another model)")
    p.add_argument("--dimension", type=int, help="new output dimension (Titan V2: 1024, 512, 256)")
    p.add_argument("--grace-days", type=float, default=3.0, help="keep superseded indexes at least this long")
    p.add_argument("--keep", type=int, default=2, help="always keep this many newest indexes")
    p.add_argument("--max-missing-text", type=int, default=0, help="abort if more vectors than this lack --text-key")
    p.add_argument("--no-delete", action="store_true", help="log the retention plan without deleting")
    p.add_argument("--rollback", action="store_true",
                   help="point back at the previous pointer value and exit (one step; see --rollback-to)")
    p.add_argument("--rollback-to", metavar="INDEX", help="point at this existing index and exit")
    p.add_argument("--region", default=os.environ.get("AWS_REGION"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    import boto3

    session = boto3.Session(region_name=a.region)
    s3v = loader_mod.make_client(a.region)
    ssm = session.client("ssm")
    if a.rollback or a.rollback_to:
        print(f"pointer {a.pointer} -> {rollback(ssm, s3v, a.bucket, a.pointer, a.rollback_to)}")
        print("pause the nightly schedule, or the next run re-embeds from this index and flips forward",
              file=sys.stderr)
        return 0
    if a.model_id != TITAN_V2:
        sys.exit(f"re-embed supports only {TITAN_V2}, got {a.model_id!r}; "
                 "replace bedrock_embedder to use another model")
    bedrock = session.client("bedrock-runtime", config=c.retry_config())

    def embed_factory(dim: int) -> Embedder:
        return bedrock_embedder(bedrock, a.model_id, dim)

    try:
        out = run(s3v=s3v, ssm=ssm, embed_factory=embed_factory, bucket=a.bucket, prefix=a.prefix,
                  pointer=a.pointer, text_key=a.text_key, dimension=a.dimension, grace_days=a.grace_days,
                  keep=a.keep, now=dt.datetime.now(dt.UTC), max_missing_text=a.max_missing_text,
                  delete=not a.no_delete)
    except ValueError as e:
        sys.exit(str(e))
    except ValidationFailed as e:
        log.error("%s", e)
        return 1
    except loader_mod.SystematicRejectError as e:
        log.error("%s; the new index was deleted and the pointer is unchanged", e)
        return 2
    out.pop("sample", None)
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
