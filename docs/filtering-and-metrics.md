# Filtering modes and distance metrics

## ENHANCED vs CLASSIC

This is the one place the index modes are explained. The README and
[limits.md](limits.md) link here.

Every index has a mode, returned by `GetIndex` as `indexMode`.

- `ENHANCED` applies the metadata filter before the vector search. Vector
  buckets created on or after September 30, 2026 create `ENHANCED` indexes.
- `CLASSIC` is the default for older buckets. A selective filter can return
  fewer than `topK` results. ([Metadata filtering](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-metadata-filtering.html))

| Metadata per vector | `ENHANCED` | `CLASSIC` |
|---|---|---|
| Total (filterable + non-filterable) | 100 KB | 40 KB |
| Filterable | 40 KB | 2 KB |
| One filterable string value, or one string in a filterable list | 2 KB | 2 KB |

Limits from the S3 Vectors limits page. ([S3 Vectors limits](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html)) The loader reads
`indexMode` from `GetIndex` and applies the matching limits. If the response
has no `indexMode` it uses the `CLASSIC` limits.

To try pre-filtering on a `CLASSIC` index without changing it, set
`queryMode=ENHANCED` on a `QueryVectors` request. When the results look
right, switch the index in place with `UpdateIndexMode`; no re-ingestion is
needed. ([Changing an index's mode](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-mode.html)) Switching back to `CLASSIC` works
only on buckets created before September 30, 2026, only from the AWS CLI, SDKs
or REST API (not the console), and only while the index has not accepted more
than 2 KB of filterable metadata per vector. ([Changing an index's mode](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-mode.html))
`update-index-mode` needs `s3vectors:UpdateIndexMode`.

The nightly job creates a new index every run, which inherits the bucket
default, so on an older bucket also set the default once (needs
`s3vectors:PutVectorBucketDefaultIndexMode`): ([S3 Vectors access management](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-access-management.html))

```bash
aws s3vectors update-index-mode --vector-bucket-name amzn-s3-demo-vector-bucket \
    --index-name docs-202610230300 --index-mode ENHANCED
aws s3vectors put-vector-bucket-default-index-mode \
    --vector-bucket-name amzn-s3-demo-vector-bucket --default-index-mode ENHANCED
```

On `ENHANCED`, a filter is capped at 100 constraints, and each value in an
`$in` list counts as one. A query over the cap returns a validation error. ([Changing an index's mode](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-index-mode.html)) Pinecone filters with long `$in` lists of document IDs need
rewriting: tag vectors with one group key (a case ID, a tenant) and filter on
that. ([S3 Vectors best practices](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-best-practices.html))

## Distance metrics

S3 Vectors supports `cosine` and `euclidean`. ([CreateIndex API](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_CreateIndex.html)) Pinecone also
has `dotproduct` ([Pinecone: create a vector index (legacy)](https://docs.pinecone.io/guides/legacy/vectors-api/create-a-vector-index)), and pgvector has `<#>` negative inner
product. ([pgvector](https://github.com/pgvector/pgvector))

| Source | Use in S3 Vectors |
|---|---|
| Pinecone `cosine`, pgvector `<=>` | `cosine` |
| Pinecone `euclidean`, pgvector `<->` | `euclidean` |
| Dot product on unit-length vectors | `cosine` (same ranking) |
| Dot product on vectors that are not unit length | no equivalent; ranking changes |

Titan Text Embeddings V2 normalizes output by default. ([Titan Text Embeddings request parameters](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html)) For
other models, check that `numpy.linalg.norm` of a sample of exported vectors
is 1.0 within float32 error before you pick `cosine`.
