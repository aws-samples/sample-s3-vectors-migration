"""Shared limits, validation, batching and pointer helpers for the migration scripts.

Every limit below comes from the S3 Vectors "Limitations and restrictions" page
or the botocore `s3vectors` service model. See README.md for links.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger("s3v_common")

# --- Documented limits -------------------------------------------------------
MAX_VECTORS_PER_PUT = 500             # Vectors per PutVectors API call
MAX_REQUEST_BYTES = 20 * 1024 * 1024  # Request payload size: up to 20 MiB
MAX_DIMENSION = 4096                  # Dimension value per vector: 1 to 4,096
MAX_KEY_LEN = 1024                    # PutInputVector.key length (botocore model)
MAX_METADATA_KEYS = 50                # Total metadata keys per vector
MAX_NON_FILTERABLE_KEYS = 10          # Non-filterable metadata keys per index
MAX_NON_FILTERABLE_KEY_NAME = 63      # Characters per non-filterable key name
MAX_VECTORS_PER_SECOND = 2500         # Inserted + deleted vectors/s per index
MAX_QUERY_RESULTS_PER_PAGE = 100      # Results per page in a QueryVectors response
# Each filterable string value (and each string in a filterable list) is capped
# at 2 KB in both index modes. Counted as 1,000 bytes, the stricter reading.
MAX_FILTERABLE_STRING_BYTES = 2 * 1000
# The docs say "KB" without defining it. Use 1,000 bytes so a record that
# passes here is under either reading.
# Limits depend on the index mode (GetIndex `indexMode`):
#   ENHANCED: total metadata 100 KB, filterable metadata 40 KB per vector
#   CLASSIC:  total metadata 40 KB,  filterable metadata 2 KB per vector
# https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html
INDEX_MODES = ("CLASSIC", "ENHANCED")
METADATA_LIMITS = {
    "CLASSIC": {"total": 40 * 1000, "filterable": 2 * 1000},
    "ENHANCED": {"total": 100 * 1000, "filterable": 40 * 1000},
}
DEFAULT_INDEX_MODE = "CLASSIC"  # used when GetIndex returns no indexMode
MAX_METADATA_BYTES = METADATA_LIMITS[DEFAULT_INDEX_MODE]["total"]
MAX_FILTERABLE_METADATA_BYTES = METADATA_LIMITS[DEFAULT_INDEX_MODE]["filterable"]

# Headroom under the 20 MiB cap for headers we do not count and for estimate
# error. The estimator is checked against botocore's serializer in tests.
DEFAULT_TARGET_BYTES = 18 * 1024 * 1024

INDEX_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
DISTANCE_METRICS = ("cosine", "euclidean")


class RecordError(ValueError):
    """A single record cannot be written to S3 Vectors as-is."""


def retry_config(max_attempts: int = 10):
    """botocore Config with adaptive retry (client-side rate limiting on top
    of standard retry). Used for the Bedrock client, which 8 threads share."""
    from botocore.config import Config

    return Config(retries={"mode": "adaptive", "max_attempts": max_attempts})


class DimensionMismatch(RecordError):
    """Records in one export have different dimensions. Not skippable: the
    export as a whole is wrong, so the run aborts."""


# --- Float handling ------------------------------------------------------------

def to_float32_list(values: Sequence[float] | np.ndarray) -> list[float]:
    """Cast to float32 and return the shortest decimal that round-trips.

    botocore serializes floats with Python's repr. A float32 widened to a
    Python float prints ~20 characters (0.10000000149011612). str(np.float32)
    prints the shortest string that parses back to the same float32 (0.1),
    which cuts the PutVectors body by ~40% with no change to stored values.

    Raises RecordError for anything that is not a flat list of finite numbers:
    strings (including a list of numeric strings), booleans, ragged lists, NaN.
    """
    if isinstance(values, (str, bytes, dict)):
        raise RecordError(f"vector must be a list of numbers, got {type(values).__name__}")
    try:
        raw = np.asarray(values)
    except (ValueError, TypeError) as e:
        raise RecordError(f"vector is not a flat list of numbers: {e}") from None
    if raw.ndim != 1:
        raise RecordError(f"vector must be 1-D, got shape {raw.shape}")
    if raw.dtype.kind not in "fiu":
        raise RecordError(f"vector must hold numbers, got dtype {raw.dtype}")
    arr = raw.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise RecordError("vector contains NaN or Infinity")
    return [float(str(x)) for x in arr]


# --- Metadata --------------------------------------------------------------------

def _json_bytes(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _encode_nested(x: Any) -> str:
    """JSON-encode a nested list or object for metadata. NaN and Infinity are
    not valid JSON, so they are rejected rather than written."""
    try:
        return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False)
    except ValueError:
        raise RecordError("metadata holds NaN or Infinity inside a nested value") from None


def normalize_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Coerce exporter metadata into types S3 Vectors documents: string,
    number, boolean, list. Drops None values; JSON-encodes nested objects."""
    if meta is not None and not isinstance(meta, dict):
        raise RecordError(f"metadata must be a JSON object, got {type(meta).__name__}")
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, dict):
            out[k] = _encode_nested(v)
        elif isinstance(v, (list, tuple)):
            items = []
            for x in v:
                if x is None:
                    continue
                if isinstance(x, (dict, list)):
                    x = _encode_nested(x)
                elif isinstance(x, float) and not math.isfinite(x):
                    raise RecordError(f"metadata {k!r} holds a value that is not finite")
                items.append(x)
            out[k] = items
        elif isinstance(v, float) and not math.isfinite(v):
            raise RecordError(f"metadata {k!r} is not finite")
        else:
            out[k] = v
    return out


def metadata_sizes(meta: dict[str, Any], non_filterable_keys: Iterable[str] = ()) -> tuple[int, int]:
    """Return (total_bytes, filterable_bytes) as compact UTF-8 JSON of each
    key/value pair. The service's exact accounting is not documented."""
    nf = set(non_filterable_keys)
    total = filterable = 0
    for k, v in meta.items():
        n = _json_bytes({k: v}) - 2  # drop the surrounding braces
        total += n
        if k not in nf:
            filterable += n
    return total, filterable


def longest_string_bytes(value: Any) -> int:
    """UTF-8 size of the longest string in a metadata value (a string, or the
    strings inside a list). 0 for numbers and booleans."""
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, list):
        return max((longest_string_bytes(x) for x in value), default=0)
    return 0


def resolve_index_mode(mode: str | None) -> str:
    """Normalize a GetIndex `indexMode` value. Missing or unknown -> CLASSIC,
    the stricter limits."""
    mode = (mode or "").upper()
    return mode if mode in METADATA_LIMITS else DEFAULT_INDEX_MODE


def validate_record(rec: dict[str, Any], dimension: int, non_filterable_keys: Iterable[str] = (),
                    distance_metric: str | None = None, index_mode: str | None = None) -> dict[str, Any]:
    """Validate one portable record and return the PutVectors item for it.

    Raises RecordError with a message that names the limit that was broken.
    """
    if isinstance(rec, MalformedLine):
        raise RecordError(rec.reason)
    if not isinstance(rec, dict):
        raise RecordError(f"record must be a JSON object, got {type(rec).__name__}")
    key = rec.get("key")
    if not isinstance(key, str) or not 1 <= len(key) <= MAX_KEY_LEN:
        raise RecordError(f"key must be a 1-{MAX_KEY_LEN} character string, got {key!r:.80}")
    vec = rec.get("vector")
    if vec is None:
        raise RecordError(f"{key}: missing 'vector'")
    data = to_float32_list(vec)
    if len(data) != dimension:
        raise RecordError(f"{key}: dimension {len(data)} != index dimension {dimension}")
    # Check for zero vectors on cosine indexes
    if distance_metric == "cosine" and all(v == 0.0 for v in data):
        raise RecordError(f"{key}: cosine distance does not support vectors with zero norm")
    meta = normalize_metadata(rec.get("metadata"))
    if len(meta) > MAX_METADATA_KEYS:
        raise RecordError(f"{key}: {len(meta)} metadata keys > {MAX_METADATA_KEYS}")
    total, filterable = metadata_sizes(meta, non_filterable_keys)
    mode = resolve_index_mode(index_mode)
    max_total, max_filterable = METADATA_LIMITS[mode]["total"], METADATA_LIMITS[mode]["filterable"]
    if total > max_total:
        raise RecordError(f"{key}: metadata {total} bytes > {max_total} total ({mode} index)")
    if filterable > max_filterable:
        raise RecordError(
            f"{key}: filterable metadata {filterable} bytes > {max_filterable} ({mode} index); "
            "move large fields (text chunks) to a non-filterable key at CreateIndex time"
        )
    nf_set = set(non_filterable_keys)
    for k, v in meta.items():
        if k not in nf_set and longest_string_bytes(v) > MAX_FILTERABLE_STRING_BYTES:
            raise RecordError(
                f"{key}: filterable string in {k!r} is over {MAX_FILTERABLE_STRING_BYTES} bytes "
                "(each filterable string value, or list element, is capped at 2 KB); "
                "make the key non-filterable at CreateIndex time"
            )
    item: dict[str, Any] = {"key": key, "data": {"float32": data}}
    if meta:
        item["metadata"] = meta
    return item


# --- Batching ------------------------------------------------------------------------

def estimate_item_bytes(item: dict[str, Any]) -> int:
    """Bytes this item adds to a botocore rest-json PutVectors body.

    botocore uses json.dumps with default separators (", ", ": ") and
    ensure_ascii=True, so match that exactly and add 2 for the list comma.
    """
    return len(json.dumps(item).encode("utf-8")) + 2


REQUEST_OVERHEAD_BYTES = 256  # {"vectorBucketName": ..., "indexName": ..., "vectors": []}


def chunk_items(items: Iterable[dict[str, Any]], max_count: int = MAX_VECTORS_PER_PUT,
                max_bytes: int = DEFAULT_TARGET_BYTES) -> Iterator[list[dict[str, Any]]]:
    """Group PutVectors items so each batch is <= max_count and <= max_bytes."""
    if not 1 <= max_count <= MAX_VECTORS_PER_PUT:
        raise ValueError(f"max_count must be 1-{MAX_VECTORS_PER_PUT}")
    batch: list[dict[str, Any]] = []
    size = REQUEST_OVERHEAD_BYTES
    for item in items:
        n = estimate_item_bytes(item)
        if REQUEST_OVERHEAD_BYTES + n > max_bytes:
            raise RecordError(f"{item.get('key')}: single item is {n} bytes, over the {max_bytes} batch budget")
        if batch and (len(batch) >= max_count or size + n > max_bytes):
            yield batch
            batch, size = [], REQUEST_OVERHEAD_BYTES
        batch.append(item)
        size += n
    if batch:
        yield batch


@dataclass
class RateLimiter:
    """Token bucket on vectors per second. The per-index ceiling is 2,500
    vectors/s across PutVectors and DeleteVectors combined."""

    rate: float = MAX_VECTORS_PER_SECOND
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _tokens: float = field(default=0.0, init=False)
    _last: float | None = field(default=None, init=False)

    def acquire(self, n: int) -> None:
        if self.rate <= 0:
            return
        now = self.clock()
        if self._last is None:
            self._last, self._tokens = now, self.rate
        self._tokens = min(self.rate, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens < n:
            wait = (n - self._tokens) / self.rate
            self.sleep(wait)
            self._last = self.clock()
            self._tokens = n
        self._tokens -= n


# --- JSONL --------------------------------------------------------------------------------

def open_private(path: str, mode: str = "w"):
    """Open a text file readable and writable by the owner only (0600).

    Exports and rejects hold the reader's vectors and chunk text, so they are
    not left readable by other users on the machine. ``mode`` is "w" or "a".
    Refuses to follow a symlink at ``path`` (O_NOFOLLOW).
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_APPEND if mode == "a" else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)  # also tighten a file that already existed
    return os.fdopen(fd, mode, encoding="utf-8")


@contextlib.contextmanager
def atomic_private(path: str):
    """Write ``path`` atomically: a 0600 temp file in the same directory,
    renamed over ``path`` only if the block finishes. A crash or exception
    leaves no partial file at ``path``."""
    tmp = f"{path}.tmp-{os.getpid()}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp, flags, 0o600)
    fh = os.fdopen(fd, "w", encoding="utf-8")
    try:
        with fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclass(frozen=True)
class MalformedLine:
    """A JSONL line that is not valid UTF-8 or JSON (for example a truncated
    last line). The loader sends it to rejects instead of aborting."""
    reason: str


def read_jsonl(path: str) -> Iterator[tuple[int, Any]]:
    """Yield (line number, parsed JSON) for each non-blank line. A line that
    does not parse yields a MalformedLine in place of the record."""
    with open(path, "rb") as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                yield lineno, json.loads(raw.decode("utf-8"))
            except UnicodeDecodeError:
                yield lineno, MalformedLine("not valid UTF-8")
            except json.JSONDecodeError as e:
                yield lineno, MalformedLine(f"invalid JSON ({e.msg})")


# --- Checkpoint bound to the input file ---------------------------------------------------

_HEAD_BYTES = 64 * 1024


def input_fingerprint(path: str) -> dict[str, Any]:
    """Identify an input file by absolute path, size and a hash of its first 64 KiB."""
    with open(path, "rb") as fh:
        head = fh.read(_HEAD_BYTES)
    return {"input": os.path.abspath(path), "size": os.path.getsize(path),
            "head_sha256": hashlib.sha256(head).hexdigest()}


def write_checkpoint(checkpoint: str, input_path: str, line: int) -> None:
    """Write the checkpoint as a 0600 file, like every other output here."""
    with atomic_private(checkpoint) as fh:
        json.dump({**input_fingerprint(input_path), "line": line}, fh)


def read_checkpoint(checkpoint: str, input_path: str) -> int:
    """Return the last input line written, or raise ValueError if the
    checkpoint is not for this input file (or is the old bare-number format)."""
    with open(checkpoint, encoding="utf-8") as fh:
        text = fh.read().strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or "line" not in data:
        raise ValueError(f"{checkpoint} is not a checkpoint written by this version; delete it to start over")
    now = input_fingerprint(input_path)
    for k in ("input", "size", "head_sha256"):
        if data.get(k) != now[k]:
            raise ValueError(f"{checkpoint} was written for a different input file ({k} differs); "
                             "delete it to start over")
    return int(data["line"])


def write_jsonl_record(fh, key: str, vector: Sequence[float], metadata: dict[str, Any] | None) -> None:
    """Write one record. Raises RecordError (so the caller can reject the row)
    for a value JSON cannot hold: NaN or Infinity, or a type with no JSON form."""
    rec = {"key": key, "vector": to_float32_list(vector), "metadata": normalize_metadata(metadata)}
    try:
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise RecordError(f"{key}: cannot be written as JSON ({e})") from None
    fh.write(line + "\n")


# --- Pointer (SSM Parameter Store) ---------------------------------------------------------

def check_index_name(name: str) -> str:
    if not INDEX_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"invalid index name {name!r}: 3-63 chars, a-z 0-9 - . , start and end with a letter or digit"
        )
    return name


def read_pointer(ssm, parameter_name: str) -> str:
    """Return the index name the pointer holds. A value that is not a valid
    index name is refused, so a bad or tampered parameter cannot send queries
    to an unexpected string."""
    value = ssm.get_parameter(Name=parameter_name)["Parameter"]["Value"]
    try:
        return check_index_name(value)
    except ValueError as e:
        raise ValueError(f"pointer {parameter_name} holds a value that is not an index name: {e}") from None


def write_pointer(ssm, parameter_name: str, index_name: str) -> int:
    """Point the alias at index_name. Returns the new parameter version."""
    check_index_name(index_name)
    resp = ssm.put_parameter(Name=parameter_name, Value=index_name, Type="String", Overwrite=True)
    return resp["Version"]


def pointer_history(ssm, parameter_name: str) -> list[str]:
    """All values the pointer has held, oldest first."""
    values: list[str] = []
    kwargs: dict[str, Any] = {"Name": parameter_name, "MaxResults": 50}
    while True:
        resp = ssm.get_parameter_history(**kwargs)
        values.extend(p["Value"] for p in sorted(resp.get("Parameters", []), key=lambda p: p["Version"]))
        token = resp.get("NextToken")
        if not token:
            return values
        kwargs["NextToken"] = token


class CachedPointer:
    """Re-read the pointer at most every `ttl` seconds so a flip reaches
    long-running processes without a restart."""

    def __init__(self, ssm, parameter_name: str, ttl: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.ssm, self.name, self.ttl, self.clock = ssm, parameter_name, ttl, clock
        self._value: str | None = None
        self._at = -math.inf

    def get(self) -> str:
        now = self.clock()
        if self._value is None or now - self._at >= self.ttl:
            try:
                self._value = read_pointer(self.ssm, self.name)
            except ValueError:
                raise
            except Exception as e:
                if self._value is None:
                    raise
                # Keep serving the last good value and try again on the next call.
                log.warning("could not re-read pointer %s, using %s: %s", self.name, self._value, e)
                return self._value
            self._at = now
        return self._value
