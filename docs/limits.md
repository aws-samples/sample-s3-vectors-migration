# Limits the loader enforces

`scripts/load_s3vectors.py` and `scripts/s3v_common.py` check these before
sending, so a bad record goes to `rejects.jsonl` instead of failing a batch.

| Limit | Value | What the loader does |
|---|---|---|
| Vectors per `PutVectors` call | 500 | `--batch-size` max 500 |
| Request payload | 20 MiB | chunks by estimated bytes, default budget 18 MiB |
| Dimension | 1 to 4,096 | rejects records whose length differs from the index |
| Key length | 1 to 1,024 characters ([botocore s3vectors service model](https://github.com/boto/botocore/tree/1.44.20/botocore/data/s3vectors)) | rejects |
| Metadata keys per vector | 50 | rejects |
| Total metadata per vector | `ENHANCED`: 100 KB. `CLASSIC`: 40 KB | rejects above 100,000 bytes (`ENHANCED`) or 40,000 bytes (`CLASSIC`) |
| Filterable metadata per vector | `ENHANCED`: 40 KB. `CLASSIC`: 2 KB | rejects above 40,000 bytes (`ENHANCED`) or 2,000 bytes (`CLASSIC`) unless the key is non-filterable. On `CLASSIC` the loader stops at 2,000 bytes, a 48-byte margin under 2 KiB (2,048 bytes), because the service does not document how it counts bytes. |
| One filterable string value, or each string in a filterable list | 2 KB, in both modes | rejects a filterable string over 2,000 bytes. A non-filterable key is exempt. Without this check a 3 KB filterable string passes locally on `ENHANCED` and fails on the server |
| Non-filterable keys per index | 10 | refuses more than 10 `--non-filterable-key` |
| Non-filterable key name length | 63 characters ([Metadata filtering](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-metadata-filtering.html)) | refuses a longer `--non-filterable-key` |
| Vectors inserted + deleted per second per index | 2,500 | client-side token bucket, `--max-vectors-per-second` |
| `PutVectors` + `DeleteVectors` requests per second per index | 1,000 | not reached at 500-vector batches |
| `PutVectors` + `DeleteVectors` throughput | 140 MBps | not checked. At 3,072+ dimensions this can bind before 2,500 vectors/s; lower `--max-vectors-per-second` if writes throttle |
| Indexes per vector bucket | 10,000 | nightly retention keeps the count flat |
| Vectors per index | 2 billion | not checked |
| Results per page in a `QueryVectors` response | 100 | `hot_index.py query --top-k` max 100 |

Metadata limits depend on the index mode, which is explained once in
[filtering-and-metrics.md](filtering-and-metrics.md#enhanced-vs-classic). The
loader reads `indexMode` from `GetIndex` and applies the matching limits, and
uses the `CLASSIC` limits if the response has none. `load_s3vectors.py
--dry-run` makes no AWS calls, so pass `--index-mode ENHANCED` to validate
against the `ENHANCED` limits; the default is `CLASSIC`. The limits in the table come from the S3 Vectors
[Limitations and restrictions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html)
page, except where a row links another source.

The docs give metadata limits in KB without saying how bytes are counted. The
validator measures compact UTF-8 JSON of each key and value and treats KB as
1,000 bytes, which is the stricter reading. A record can still fail
server-side with `400 Bad Request`. ([Inserting vectors into a vector index](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-create.html)) When that happens the
loader bisects the batch, writes the bad record to `rejects.jsonl`, and keeps
going. If `--max-consecutive-rejects` (default 20) single records in a row
are rejected by the service with no successful write between them, the
problem is request-wide rather than per record, so the loader stops and exits
2 instead of bisecting every batch down to single calls. The count uses the
loader's own classification (a single-record `ValidationException`), not the
text of the service's message.

Writes are idempotent by key: a `PutVectors` with an existing key overwrites
that vector completely. ([Inserting vectors into a vector index](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-create.html)) Rerunning a load is safe, and
`--checkpoint` skips lines already written. The checkpoint records the input
file's path, size and a hash of its first 64 KiB, so a checkpoint from a
different file stops the run instead of silently skipping lines.

Input lines that are not valid UTF-8 or JSON (for example a truncated last
line), records that are not JSON objects, vectors that are strings or ragged,
and non-object metadata go to `rejects.jsonl` with the line number. Each
`rejects.jsonl` row holds only the key and the reason, not the vector or text.

The loader rejects all-zero vectors on indexes with the `cosine` distance
metric, because the cosine of a zero-length vector is undefined. This is the
loader's own check, made before sending; the rejected record goes to
`rejects.jsonl`.

## The 20 MiB cap hits before 500 vectors at high dimensions

The request payload cap is 20 MiB. ([S3 Vectors limits](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html)) botocore sends `PutVectors` as JSON and prints each float with Python's
`repr`. ([botocore serializer](https://github.com/boto/botocore/blob/1.44.20/botocore/serialize.py)) A float32 widened to a Python float prints as
`0.10000000149011612`. The loader casts each component to float32 and keeps
the shortest decimal that parses back to the same float32, which the service
stores unchanged because it converts input to float32 anyway. ([Inserting vectors into a vector index](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-create.html), [PutVectors API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_PutVectors.html))
Request body size for 500 unit-norm vectors with short keys and no metadata,
as botocore 1.44.20 serializes it (the byte estimate in `s3v_common.py` gives the
same figures, and a test checks it against botocore's serializer):

| Dimension | Widened float repr | Shortest float32 repr |
|---|---|---|
| 1024 | 10.84 MiB | 6.57 MiB |
| 1536 | 16.32 MiB | 9.91 MiB |
| 3072 | 32.83 MiB | 20.00 MiB |
| 4096 | 43.88 MiB | 26.77 MiB |

At 3072 dimensions and up, a full 500-vector batch is at or over the cap even
after trimming, so the loader splits it. Text chunks in metadata push smaller
dimensions over too: 500 vectors at the 40 KB `CLASSIC` metadata maximum is
20 MB of metadata alone (100 KB on `ENHANCED` is 50 MB). ([S3 Vectors limits](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html))

## Throttling and capacity errors

The client uses botocore `adaptive` retry with 10 total attempts. Standard and
adaptive modes both classify `TooManyRequestsException` as throttling and
retry 500/502/503/504. ([botocore retry handler](https://github.com/boto/botocore/blob/1.44.20/botocore/retries/standard.py)) Exceeding the per-index rates returns
`429 TooManyRequestsException`. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html)) If a 429 or a request timeout
survives those retries, the loader backs off and halves the batch, like the
503 case below.

`ServiceUnavailableException` (503) has a second meaning on `PutVectors`: a
batch larger than current capacity is rejected with it. ([PutVectors API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_PutVectors.html)) If a
503 survives botocore's retries, the loader backs off and halves the batch
(up to 5 times per batch).

## QueryVectors returns one page of up to 100

`QueryVectors` accepts `topK` up to 10,000 but returns up to 100 results per
page, with a `nextToken` for the rest. ([S3 Vectors limits](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html)) `hot_index.py`
reads one page per index, so `--top-k` above 100 is refused with an error
rather than silently merging only the first page.
