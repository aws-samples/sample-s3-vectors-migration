# Migrate vectors from Pinecone or pgvector to Amazon S3 Vectors

Scripts that move embeddings from a Pinecone namespace or a pgvector table
into Amazon S3 Vectors without changing how the application retrieves them.

- **Query:** `QueryVectors` returns the top-K nearest vectors by `cosine` or
  `euclidean` distance, with metadata filters. ([QueryVectors API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_QueryVectors.html)) AWS quotes
  sub-second latency for cold queries and as low as 100 ms for warm ones. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html))
- **Cost:** storage, `PutVectors` writes (billed per GB, with a 128 KB minimum
  per call) and queries (a per-request fee, data processed and data returned). ([Amazon S3 pricing](https://aws.amazon.com/s3/pricing/))
- **Ingest:** a bulk loader that stays inside the `PutVectors` limits.
- **Second index:** an optional small index holding a filtered subset, queried
  together with the main index.
- **Retrievers:** LangChain (`AmazonS3Vectors`) and LlamaIndex
  (`S3VectorStore`) retrievers that follow a pointer. The pointer is an SSM
  Parameter Store `String` parameter that holds the name of the active index.
- **Re-embed:** a nightly job that writes a new index and flips the pointer.

> This sample is for learning and demonstration. It isn't meant for production use as is.

Everything goes through a portable JSONL file, one record per line:

```json
{"key": "doc-0001", "vector": [0.0123, -0.0456, ...], "metadata": {"source": "s3://amzn-s3-demo-bucket/a.pdf", "text": "..."}}
```

| Script | Does |
|---|---|
| `scripts/export_pinecone.py` | `Index.list` + `Index.fetch` per namespace to JSONL |
| `scripts/export_pgvector.py` | server-side cursor over a pgvector table to JSONL |
| `scripts/load_s3vectors.py` | validates, chunks by count and bytes, writes with `PutVectors` |
| `scripts/hot_index.py` | copies a filtered subset into a second index; queries both and merges by distance |
| `scripts/retriever_langchain.py` | `AmazonS3Vectors` retriever that follows the SSM pointer |
| `scripts/retriever_llamaindex.py` | `S3VectorStore` retriever that follows the SSM pointer |
| `scripts/reembed_nightly.py` | new dated index, validate, flip the pointer, expire old indexes |

The limits the loader enforces, and why 3,072-dimension batches split before
500 vectors, are in [docs/limits.md](docs/limits.md). Symptoms and fixes are
in [docs/troubleshooting.md](docs/troubleshooting.md). The two index modes,
`ENHANCED` and `CLASSIC`, are explained once in
[docs/filtering-and-metrics.md](docs/filtering-and-metrics.md#enhanced-vs-classic).

## Prerequisites

- Python 3.11 to 3.13 and the pinned versions in `requirements.txt` (the
  tests pass on 3.11, 3.12 and 3.13). `llama-index-vector-stores-s3==0.5.0`
  needs Python below 3.14, so `pip install` fails on 3.14 and later.
- An AWS account, credentials the AWS CLI and boto3 can find (environment
  variables, shared config or an instance role), and a Region that supports S3
  Vectors. ([S3 Vectors Regions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-regions-quotas.html)) Set the Region once with
  `export AWS_DEFAULT_REGION=<region>`, or pass `--region` to a script.
- For Pinecone: a serverless index and `PINECONE_API_KEY` in the environment.
  The exporter covers Pinecone's legacy vector indexes (the legacy Vectors
  API: `Index.list` and `Index.fetch`). Pinecone describes it as "a legacy
  vector index" and says "New projects should use the Documents API". ([Pinecone: list vector IDs (legacy)](https://docs.pinecone.io/guides/legacy/vectors-api/list-vector-ids)) Document indexes (Documents API) are out of scope.
- For pgvector: `PG_DSN` in the environment and `CREATE EXTENSION vector` already applied.
- For re-embedding: Bedrock access to `amazon.titan-embed-text-v2:0`. The
  nightly job is Titan Text Embeddings V2 only and rejects any other
  `--model-id`; replace `bedrock_embedder` to use a different model. ([Titan embedding models](https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html))

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q          # offline; no AWS or Pinecone calls
```

Secrets stay in environment variables. No script takes an API key or DSN as
a flag, because flags end up in shell history and `ps` output. Set them with
`read -rs` so they are not typed into the history either.

## Run order

```bash
# 0. Create the vector bucket (needs s3vectors:CreateVectorBucket)
aws s3vectors create-vector-bucket --vector-bucket-name amzn-s3-demo-vector-bucket

# 1. Export (pick one)
read -rs PINECONE_API_KEY; export PINECONE_API_KEY
python scripts/export_pinecone.py \
    --index product-search --namespace en --out export.jsonl

read -rs PG_DSN; export PG_DSN    # postgresql://app@db/app?sslmode=verify-full
python scripts/export_pgvector.py \
    --table public.documents --id-column id --vector-column embedding \
    --metadata-column source --jsonb-column attrs --out export.jsonl

# 2. Check it offline: dimension, metadata sizes, batch plan.
#    Add --index-mode ENHANCED if the index will be ENHANCED (see below).
python scripts/load_s3vectors.py --input export.jsonl --bucket amzn-s3-demo-vector-bucket \
    --index docs-202610230300 --dimension 1024 --non-filterable-key text --dry-run

# 3. Create the index and load
python scripts/load_s3vectors.py --input export.jsonl --bucket amzn-s3-demo-vector-bucket \
    --index docs-202610230300 --create-index --dimension 1024 \
    --distance-metric cosine --non-filterable-key text --checkpoint load.checkpoint

# 4. Point the app at it
aws ssm put-parameter --name /vectors/docs/active --type String \
    --value docs-202610230300 --overwrite

# 5. Query through the retriever
python scripts/retriever_langchain.py --bucket amzn-s3-demo-vector-bucket \
    --pointer /vectors/docs/active --text-key text "how do I rotate keys"

# 6. Schedule the re-embed (cron, EventBridge Scheduler, or a container task)
python scripts/reembed_nightly.py --bucket amzn-s3-demo-vector-bucket --prefix docs \
    --pointer /vectors/docs/active --text-key text --grace-days 3 --keep 2

# 7. Delete the local export once the load is verified
rm export.jsonl load.checkpoint
```

Step 2 makes no AWS calls, so it cannot read the index mode. It applies the
`CLASSIC` limits unless you pass `--index-mode ENHANCED`. Pass it when your
bucket was created on or after September 30, 2026, which makes its indexes
`ENHANCED`. Step 3 reads the real mode from the index.

Exports are written to a temp file and renamed when finished, so a crash never
leaves a partial `export.jsonl`. Exit codes of the exporters: 0 complete, 1
some records were rejected (see `<out>.rejects.jsonl`), 3 (Pinecone) some
listed IDs were not returned by `fetch`; pass `--allow-gaps` if you expect
deletes during the export. The pgvector connection is read-only
(`conn.read_only = True`).

`export.jsonl` holds your vectors and chunk text in plain text. The scripts
create it, `rejects.jsonl` and the load checkpoint readable by your user only
(mode 0600) and refuse to write through a symlink. `rejects.jsonl` holds only
each rejected record's key and the reason, not its vector or text. Delete the
export when the load is done.

`export_pgvector.py` refuses a `PG_DSN` that does not set `sslmode` to
`require`, `verify-ca` or `verify-full`, because libpq's default (`prefer`)
falls back to plain text. Use `verify-full`. Pass `--allow-insecure` only for a
database you reach over a trusted network. `--where` is added to the query as
written, so only pass a filter you wrote yourself, never user input. The
read-only connection stops it from writing, but not from reading other tables
the role can see. Connect with a database role that can read only the exported
table.

Name the first index the way the nightly job does (`<prefix>-YYYYMMDDHHMM`)
so retention can manage it later. Index names are 3 to 63 characters of
lowercase letters, digits, hyphens and dots, starting and ending with a
letter or digit. ([Vector indexes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-indexes.html))

## Metadata: decide non-filterable keys before you create the index

Non-filterable keys are set at `CreateIndex` and can't change afterward, and
neither can the index name, dimension, or distance metric. ([Vector indexes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-indexes.html))

- Put the chunk text, and anything else over a few hundred bytes you only
  read back, in a non-filterable key. AWS recommends this for text chunks
  you need only for reference. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html)) The metadata limits per
  vector depend on the index mode and are in
  [docs/filtering-and-metrics.md](docs/filtering-and-metrics.md#enhanced-vs-classic).
  On `CLASSIC`, a 2 KB filterable limit rejects most RAG records without a
  non-filterable text key. Each filterable string is also capped at 2 KB in
  both modes.
- The loader reads the mode from `GetIndex` and applies the matching limits;
  see [docs/limits.md](docs/limits.md).
- Values can be string, number, boolean, or list. ([Inserting vectors into a vector index](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-create.html)) The
  exporters drop `null` values and JSON-encode nested objects into strings.
  `NaN` and `Infinity` are not valid JSON, so a record that holds one is
  rejected.
- Pinecone namespaces have no equivalent. Load each namespace into its own
  index (AWS recommends dividing vectors across indexes ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html))), or
  merge them with `--key-prefix en#` and `--add-namespace-metadata`.

### Filtering and distance metrics

A selective filter can return fewer than `topK` results on a `CLASSIC` index.
Test with `queryMode=ENHANCED` per query, then switch the index and the bucket
default; the steps and CLI commands are in
[docs/filtering-and-metrics.md](docs/filtering-and-metrics.md#enhanced-vs-classic).
S3 Vectors has `cosine` and `euclidean` only, so Pinecone `dotproduct` and
pgvector `<#>` map to `cosine` only on unit-length vectors. Details and the
100-constraint filter cap:
[docs/filtering-and-metrics.md](docs/filtering-and-metrics.md).

## Optional: a smaller second index

AWS recommends dividing vectors across multiple indexes to improve query
performance per index. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html)) This sample's second index is one way
to do that: keep the full corpus in the main index, and copy only the vectors
one query path needs (for example a tenant, or recently updated records) into
a second, smaller index. It is an ordinary S3 Vectors index. The AWS pages
don't say how much latency it saves, so measure it on your queries.

Name it `hot-<prefix>`, for example `hot-docs`. That name does not match the
`<prefix>-????????????` resource in the nightly job's IAM policy, so the
nightly job can neither change nor delete it.

```bash
python scripts/hot_index.py build --input export.jsonl --bucket amzn-s3-demo-vector-bucket \
    --hot-index hot-docs --create-index --dimension 1024 --non-filterable-key text \
    --eq tier=gold --gte updated_at=1767225600
python scripts/hot_index.py query --bucket amzn-s3-demo-vector-bucket --index hot-docs \
    --pointer /vectors/docs/active --vector-json q.json --top-k 10
```

`--eq tier=gold` keeps records whose metadata key `tier` equals `gold`.
`--gte updated_at=1767225600` keeps records whose numeric `updated_at` is at
least that value, here a Unix time in seconds. Both keys must exist in your
export's metadata. `q.json` is a JSON list of floats with the index's
dimension: the embedding of your query text, made with the same model as the
index. To try the command first, make a random one:
`python -c "import json, random; print(json.dumps([random.random() for _ in range(1024)]))" > q.json`.

`build` creates the hot index only with `--create-index`, so a typo in
`--hot-index` is an error and not a new empty index. `--eq` is typed: `true`
is a boolean, `5` or `5.0` a number, anything else a string (quote it, `"5"`,
to force a string). Input lines that are not valid JSON objects go to the
rejects file, as in the main loader.

`query` runs both indexes in parallel with `returnDistance=true` and merges by
distance, which is how AWS documents splitting a filtered query. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html))
It asks for no metadata, since it prints only keys and distances.
`--pointer` resolves the full index from SSM so it follows the nightly flip.
`--top-k` is capped at 100, the page size of a `QueryVectors` response.

The nightly job does not rebuild `hot-docs`. Distances are only comparable
when both indexes hold vectors from the same model and dimension, so a run
that changes `--model-id` or `--dimension` must rebuild the second index from
the new index before the pointer flips. Otherwise the merge returns wrong
results, or fails on dimension.

For hybrid keyword search, S3 Vectors can mark a metadata field such as
`text` as full-text searchable and fuse BM25 and vector results in one
`QueryVectors` call. This needs an `ENHANCED` index. ([S3 Vectors hybrid search](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-hybrid-search.html)) For
applications that need millisecond response times, AWS documents a one-time
export to OpenSearch Serverless that does not stay in sync. ([S3 Vectors with OpenSearch Service](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-opensearch.html))
If the app already runs Postgres, leaving the subset in pgvector also works
with `hot_index.merge_by_distance`, since `<=>` is cosine distance. ([pgvector](https://github.com/pgvector/pgvector))

## Switching the retriever

Query with the same embedding model (and output dimension) that produced the
stored vectors. Otherwise the results are noise.

The Python snippets below import the scripts as modules. Run them from the
`scripts/` directory or with `PYTHONPATH=scripts`. A test runs both snippets
as written.

### LangChain

Build the retriever once and reuse it. `PointerAwareS3Vectors` resolves the
store from the pointer on every query, so the retriever follows a flip. A
retriever from `AmazonS3Vectors.as_retriever()` binds the one index that was
current when you called it and keeps querying that index after a flip.

```python
import boto3
from langchain_aws import BedrockEmbeddings

import s3v_common as c
from retriever_langchain import PointerAwareS3Vectors

session = boto3.Session()
store = PointerAwareS3Vectors(
    bucket="amzn-s3-demo-vector-bucket",
    pointer=c.CachedPointer(session.client("ssm"), "/vectors/docs/active", ttl=60),
    embedding=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0"),
    text_key="text",                          # sets page_content_metadata_key; default is "_page_content"
    client=session.client("s3vectors"),
)
retriever = store.as_retriever(k=4, filter={"tenant": "acme"})   # a LangChain BaseRetriever
```

The store reads the distance metric from `GetIndex` each time the index
changes, so scores are right on a `euclidean` index.

For a fixed index you can use the store directly:
`AmazonS3Vectors(vector_bucket_name=..., index_name=..., embedding=...,
page_content_metadata_key="text", create_index_if_not_exist=False)`.

Two defaults bite on migrated data (langchain-aws 1.10.2): ([langchain-aws S3 Vectors store](https://github.com/langchain-ai/langchain-aws/blob/langchain-aws%3D%3D1.10.2/libs/aws/langchain_aws/vectorstores/s3_vectors/base.py))

- `page_content_metadata_key` defaults to `_page_content`. If your text is
  under another key, every `Document.page_content` comes back as `""` with no
  error.
- `create_index_if_not_exist` defaults to `True`. A wrong index name on a
  write path creates a new empty index instead of failing.

### LlamaIndex

`PointerAwareRetriever` is a LlamaIndex `BaseRetriever`, so it works in query
engines and agents. It follows the pointer and reads the distance metric from
`GetIndex`, so scores are right on a `euclidean` index.

```python
import boto3
from llama_index.embeddings.bedrock import BedrockEmbedding

import s3v_common as c
from retriever_llamaindex import PointerAwareRetriever

session = boto3.Session()
embed = BedrockEmbedding(model_name="amazon.titan-embed-text-v2:0",
                         client=session.client("bedrock-runtime"),
                         additional_kwargs={"dimensions": 1024})
retriever = PointerAwareRetriever(
    bucket="amzn-s3-demo-vector-bucket",
    pointer=c.CachedPointer(session.client("ssm"), "/vectors/docs/active", ttl=60),
    text_key="text",                          # required for data LlamaIndex did not write
    embed_model=embed,
    session=session,
    k=4,
)
nodes = retriever.retrieve("how do I rotate keys")
```

For one fixed index, build `S3VectorStore(index_name_or_arn=..., bucket_name_or_arn=...,
text_field="text", distance_metric="cosine")` directly. The distance metric
must match the index. With `text_field=None`, `S3VectorStore` rebuilds nodes
from LlamaIndex's own `_node_content` metadata, which Pinecone and pgvector
exports don't have. ([LlamaIndex S3 vector store](https://github.com/run-llama/llama_index/blob/abf5e30743f8c2c46fce69c9a935091e10423fb9/llama-index-integrations/vector_stores/llama-index-vector-stores-s3/llama_index/vector_stores/s3/base.py)) `BedrockEmbedding` has no `dimensions`
field; it forwards `additional_kwargs["dimensions"]` only for
`amazon.titan-embed-text-v2:0`. ([LlamaIndex Bedrock embeddings](https://github.com/run-llama/llama_index/blob/abf5e30743f8c2c46fce69c9a935091e10423fb9/llama-index-integrations/embeddings/llama-index-embeddings-bedrock/llama_index/embeddings/bedrock/base.py))

### Pointer TTL and the flip

Both wrappers (`PointerAwareS3Vectors`, `PointerAwareRetriever`) re-read the
SSM pointer at most every `--pointer-ttl` seconds (default 60) and rebuild the
store when the name changes. A retriever you built once moves to the new index
after the next query past the TTL, with no restart. If SSM fails after the TTL
has passed, the wrapper keeps using the last index name and tries again on the
next query. A pointer value that is not a valid index name is an error.

That only covers the index name. When a re-embed changes the model or
`--dimension`, every query-side embedder (both retrievers, `hot_index.py`
callers, any service with its own client) has to change in lockstep with the
flip. Deploy the new embedder config and flip the pointer in the same window,
or queries embed in one space and search another for up to one TTL.

## Nightly re-embed and the pointer swap

S3 Vectors has no rename or alias, and an index's dimension, metric, and
non-filterable keys are fixed at creation. ([Vector indexes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-indexes.html)) A re-embed
writes a new index, and the app finds it through the SSM pointer.

`reembed_nightly.py`:

1. Reads the pointer and calls `GetIndex` on the current index for metric,
   dimension, non-filterable keys, full-text (`textSearchConfigurations`)
   settings, index mode and any per-index KMS key. ([GetIndex API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_GetIndex.html))
   The output dimension is `--dimension` if given, otherwise the current
   index's dimension, and the embedder is built with it before anything is
   created.
2. Creates `<prefix>-YYYYMMDDHHMM` with the same settings. Pass `--dimension`
   to change it (Titan V2 accepts 1024, 512, or 256). ([Titan Text Embeddings request parameters](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html))
   `CreateIndex` has no index-mode parameter, so the new index takes the
   bucket default. The job reads the new index's mode back, switches it with
   `UpdateIndexMode` when the source is `ENHANCED` and the new index is not,
   and validates records against the limits of the mode the new index has. ([Changing an index's mode](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-mode.html))
3. Pages `ListVectors` on the current index with `returnMetadata=true`,
   embeds `metadata[--text-key]` with Bedrock, and writes with the same loader
   as the initial load. ([ListVectors API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_ListVectors.html)) The Bedrock client uses adaptive
   retry. The first page checks that the embedder returns the index
   dimension, so a mismatch stops before the corpus is embedded. A text that
   Bedrock refuses with `ValidationException` (for example one over the
   model's input limit) is left out and counted with the vectors that lack
   text.
4. Validates before flipping. `GetIndex` returns no vector count,
   so the job pages `ListVectors` keys-only and compares the count with what it
   wrote, then self-queries 20 sampled vectors and requires 90% to come back
   in their own top 5. Checking right after the load is sound because writes
   to S3 Vectors are strongly consistent. ([Working with S3 Vectors](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html)) An empty source
   index is a failure, not a flip to an empty index.
5. Counts the source keys again. Vectors written to the source while the job
   ran are not in the new index; the job logs the difference and prints it as
   `source_drift`. Pause writes to the source during the run if you need an
   exact copy. A late write is picked up by the next run.
6. Re-reads the pointer. If it no longer holds the value read in step 1, for
   example after a manual rollback or because another run flipped first, the
   job stops without flipping. Then it flips the pointer with `PutParameter`
   and `Overwrite=true`. ([PutParameter API](https://docs.aws.amazon.com/systems-manager/latest/APIReference/API_PutParameter.html)) SSM has no conditional write, so the
   re-read narrows the window and does not close it.
7. Deletes indexes under the prefix whose `creationTime` is older than
   `--grace-days`, always keeping the newest `--keep` and never the current or
   previous target. Only `<prefix>-` plus 12 digits is considered, so a name
   such as `hot-docs` is never touched. A delete that fails (for example
   `AccessDeniedException`) is logged and listed as `delete_failed` in the
   JSON summary. The flip is not undone and the exit code stays 0.

Any failure before the flip deletes the new index, leaves the pointer
unchanged and exits non-zero: 1 for a validation failure, 2 when the loader
hits `--max-consecutive-rejects` (`SystematicRejectError`).

The job re-embeds from the text stored in the current index, so it needs a
non-filterable `text` key. If more than `--max-missing-text` vectors lack it,
the run aborts before the flip. If your source of truth is elsewhere, replace
`iter_source` with a reader over that.

Each run holds `--keep` full copies of the index plus anything inside
`--grace-days`, and pays Bedrock for one embedding per vector. S3 Vectors
rates are on the [Amazon S3 pricing](https://aws.amazon.com/s3/pricing/) page.

### Rollback

`--rollback` reads `GetParameterHistory` ([GetParameterHistory API](https://docs.aws.amazon.com/systems-manager/latest/APIReference/API_GetParameterHistory.html)) and points back at
the last value that differs from the current one, after checking the index
still exists:

```bash
python scripts/reembed_nightly.py --bucket amzn-s3-demo-vector-bucket --prefix docs \
    --pointer /vectors/docs/active --rollback
```

It is one step and it writes a new version: on history `[A, B, A]` a second
`--rollback` returns to B, the bad index. Name the target instead:

```bash
python scripts/reembed_nightly.py --bucket amzn-s3-demo-vector-bucket --prefix docs \
    --pointer /vectors/docs/active --rollback-to docs-202610220300
```

Both commands log the target's dimension and warn if it differs from the
index you are rolling back from. Then the query-side embedder must be rolled
back too.

Pause the schedule after any rollback. Otherwise the next run re-embeds and
flips forward again.

Parameter Store keeps up to 100 versions of a parameter, so history length is
not the constraint. ([Parameter versions](https://docs.aws.amazon.com/systems-manager/latest/userguide/sysman-paramstore-versions.html)) Retention is: `--grace-days` counts from
an index's `creationTime`, not from when it was superseded, so a previous
index can expire up to one run interval sooner than `--grace-days` suggests.
`--keep 2` always keeps the newest two.

## IAM

S3 Vectors actions authorize on two resource types. `ListIndexes` and
`PutVectorBucketDefaultIndexMode` use the vector bucket ARN. Every other
action used here (`GetIndex`, `CreateIndex`, `UpdateIndexMode`, `PutVectors`,
`GetVectors`, `ListVectors`, `QueryVectors`, `DeleteIndex`) uses the index
ARN. ([S3 Vectors IAM reference](https://docs.aws.amazon.com/service-authorization/latest/reference/list_s3vectors.html)) Scoping `ListIndexes` to `.../index/<prefix>-*` denies
it, and so denies the nightly retention step. Replace `<region>`,
`<account>`, `<bucket>` and `<prefix>`.

The index resource `<prefix>-????????????` matches `<prefix>-` plus 12
characters, the shape of the names the nightly job creates. In an IAM resource
ARN, `?` matches any single character and `*` any run of characters. ([IAM Resource element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_resource.html)) It does not match a second index named `hot-<prefix>`.

| Role | Used by | Actions |
|---|---|---|
| Loader | `load_s3vectors.py`, `hot_index.py build` | `GetIndex`, `CreateIndex`, `PutVectors` on the index ARN. |
| Retriever | both retrievers, `hot_index.py query` | `QueryVectors`, `GetVectors`, `GetIndex` on the index ARN; `ssm:GetParameter`; `bedrock:InvokeModel`. `GetIndex` is for the metric lookup both retrievers make. |
| Nightly job | `reembed_nightly.py` | Index ARN: `GetIndex`, `CreateIndex`, `UpdateIndexMode`, `ListVectors`, `GetVectors`, `PutVectors`, `QueryVectors`, `DeleteIndex`. Bucket ARN: `ListIndexes`. Plus `ssm:GetParameter`, `ssm:PutParameter`, `bedrock:InvokeModel`. |
| Rollback | `reembed_nightly.py --rollback` | `GetIndex` on the index ARN; `ssm:GetParameter`, `ssm:GetParameterHistory`, `ssm:PutParameter`. |
| One-time admin | switching modes | `UpdateIndexMode` on the index ARN; `PutVectorBucketDefaultIndexMode` on the bucket ARN. |

The retriever needs `s3vectors:GetVectors` as well as `QueryVectors`: any query
with a filter or `returnMetadata=true` fails with 403 without it. ([QueryVectors API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_QueryVectors.html))
Both LangChain and LlamaIndex always request metadata.
`hot_index.py query` requests no metadata, so it needs `GetVectors` only when
you pass `--filter-json`.

The query embedding calls `bedrock:InvokeModel`. The InvokeModel API page says
the call needs that action "on both the inference target and the project", and
on the default project when you name none. ([InvokeModel API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html)) The `Embed`
statements below list the Titan V2 foundation model and every project in the
account. A `project` resource has the ARN
`arn:aws:bedrock:<region>:<account>:project/<id>`. ([Bedrock IAM reference](https://docs.aws.amazon.com/service-authorization/latest/reference/list_bedrock.html)) If you
call the model through an inference profile, put the profile's ARN in place of
the foundation-model ARN.

Nightly job policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "IndexActions",
      "Effect": "Allow",
      "Action": [
        "s3vectors:GetIndex", "s3vectors:CreateIndex", "s3vectors:UpdateIndexMode",
        "s3vectors:ListVectors", "s3vectors:GetVectors", "s3vectors:PutVectors",
        "s3vectors:QueryVectors", "s3vectors:DeleteIndex"
      ],
      "Resource": "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/<prefix>-????????????"
    },
    {
      "Sid": "ListIndexesOnTheBucket",
      "Effect": "Allow",
      "Action": "s3vectors:ListIndexes",
      "Resource": "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>"
    },
    {
      "Sid": "Pointer",
      "Effect": "Allow",
      "Action": ["ssm:GetParameter", "ssm:GetParameterHistory", "ssm:PutParameter"],
      "Resource": "arn:aws:ssm:<region>:<account>:parameter/vectors/docs/active"
    },
    {
      "Sid": "Embed",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:<region>::foundation-model/amazon.titan-embed-text-v2:0",
        "arn:aws:bedrock:<region>:<account>:project/*"
      ]
    }
  ]
}
```

Retriever:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "Query",
      "Effect": "Allow",
      "Action": ["s3vectors:QueryVectors", "s3vectors:GetVectors", "s3vectors:GetIndex"],
      "Resource": [
        "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/<prefix>-????????????",
        "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/hot-<prefix>"
      ]
    },
    {
      "Sid": "Pointer",
      "Effect": "Allow",
      "Action": "ssm:GetParameter",
      "Resource": "arn:aws:ssm:<region>:<account>:parameter/vectors/docs/active"
    },
    {
      "Sid": "Embed",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:<region>::foundation-model/amazon.titan-embed-text-v2:0",
        "arn:aws:bedrock:<region>:<account>:project/*"
      ]
    }
  ]
}
```

Drop the `hot-<prefix>` resource if you do not use the second index.

Loader. The second resource is for `hot_index.py build`; drop it if you do not
use that script:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3vectors:GetIndex", "s3vectors:CreateIndex", "s3vectors:PutVectors"],
      "Resource": [
        "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/<prefix>-????????????",
        "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/hot-<prefix>"
      ]
    }
  ]
}
```

One-time admin, to move a bucket and its indexes to `ENHANCED`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "s3vectors:PutVectorBucketDefaultIndexMode",
      "Resource": "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>"
    },
    {
      "Effect": "Allow",
      "Action": "s3vectors:UpdateIndexMode",
      "Resource": "arn:aws:s3vectors:<region>:<account>:bucket/<bucket>/index/*"
    }
  ]
}
```

### SSE-KMS buckets and indexes

New buckets default to SSE-S3. ([CreateVectorBucket API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_CreateVectorBucket.html)) On an SSE-KMS bucket or
index, every role above also needs `kms:Decrypt` on the customer managed key
for vector operations. ([S3 Vectors encryption](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-data-encryption.html)) Add this statement to each role's
policy:

```json
{
  "Effect": "Allow",
  "Action": "kms:Decrypt",
  "Resource": "arn:aws:kms:<region>:<account>:key/<key-id>"
}
```

Add this statement to the KMS key policy so the S3 Vectors service principal
can decrypt. The key must be given as a full ARN; key IDs and aliases aren't
supported. ([S3 Vectors encryption](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-data-encryption.html))

```json
{
  "Sid": "AllowS3VectorsServicePrincipal",
  "Effect": "Allow",
  "Principal": {"Service": "indexing.s3vectors.amazonaws.com"},
  "Action": "kms:Decrypt",
  "Resource": "*",
  "Condition": {
    "ArnLike": {"aws:SourceArn": "arn:aws:s3vectors:<region>:<account>:bucket/*"},
    "StringEquals": {"aws:SourceAccount": "<account>"},
    "ForAnyValue:StringEquals": {"kms:EncryptionContextKeys": ["aws:s3vectors:arn", "aws:s3vectors:resource-id"]}
  }
}
```

## Cleanup

Check the pointer before you delete anything: `delete-index` on the active
index takes the app down.

```bash
aws ssm get-parameter --name /vectors/docs/active --query Parameter.Value
aws s3vectors list-indexes --vector-bucket-name amzn-s3-demo-vector-bucket --prefix docs
aws s3vectors delete-index --vector-bucket-name amzn-s3-demo-vector-bucket --index-name docs-202610230300
aws s3vectors delete-index --vector-bucket-name amzn-s3-demo-vector-bucket --index-name hot-docs
aws ssm delete-parameter --name /vectors/docs/active
aws s3vectors delete-vector-bucket --vector-bucket-name amzn-s3-demo-vector-bucket
```

`DeleteVectorBucket` only deletes an empty bucket. ([S3 Vectors access management](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-access-management.html))

## Tests

`python -m pytest -q` runs offline. It uses botocore `Stubber` (with an
unsigned client, so no credentials) for request shapes, an in-memory S3
Vectors and SSM fake for the end-to-end nightly run, and fakes in place of the
Pinecone and Bedrock clients.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
