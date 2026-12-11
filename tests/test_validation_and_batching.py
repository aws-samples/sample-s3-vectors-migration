import json

import numpy as np
import pytest
import s3v_common as c
from botocore.serialize import create_serializer

# ---------- float32 handling ----------

def test_float32_shortest_repr_round_trips_exactly():
    rng = np.random.default_rng(1)
    v = rng.standard_normal(1024).astype(np.float32)
    out = c.to_float32_list(v.astype(np.float64))
    assert np.array_equal(np.asarray(out, dtype=np.float32), v)
    # and is shorter than the widened float64 repr
    assert len(json.dumps(out)) < 0.75 * len(json.dumps([float(x) for x in v]))


@pytest.mark.parametrize("bad", [[0.1, float("nan")], [float("inf"), 0.0]])
def test_non_finite_rejected(bad):
    with pytest.raises(c.RecordError, match="NaN or Infinity"):
        c.to_float32_list(bad)


# ---------- metadata validator ----------

def rec(meta, dim=4, key="k1"):
    return {"key": key, "vector": [0.5] * dim, "metadata": meta}


def test_valid_record_becomes_put_item():
    item = c.validate_record(rec({"source": "s3://amzn-s3-demo-bucket/k", "year": 2024, "tags": ["a", "b"]}), 4)
    assert item == {"key": "k1", "data": {"float32": [0.5] * 4},
                    "metadata": {"source": "s3://amzn-s3-demo-bucket/k", "year": 2024, "tags": ["a", "b"]}}


def test_dimension_mismatch():
    with pytest.raises(c.RecordError, match="dimension 4 != index dimension 8"):
        c.validate_record(rec({}), 8)


@pytest.mark.parametrize("key", ["", "x" * 1025, None])
def test_key_length(key):
    with pytest.raises(c.RecordError, match="key must be"):
        c.validate_record(rec({}, key=key), 4)


def test_key_at_limit_ok():
    assert c.validate_record(rec({}, key="x" * 1024), 4)["key"] == "x" * 1024


def test_more_than_50_keys_rejected():
    with pytest.raises(c.RecordError, match="51 metadata keys > 50"):
        c.validate_record(rec({f"k{i}": i for i in range(51)}), 4)


def test_filterable_limit_is_2kb_unless_key_is_non_filterable():
    big = {"text": "x" * 3000}
    with pytest.raises(c.RecordError, match="filterable metadata .* > 2000"):
        c.validate_record(rec(big), 4)
    # same record passes when 'text' is configured non-filterable
    assert c.validate_record(rec(big), 4, non_filterable_keys=["text"])["metadata"]["text"] == "x" * 3000


def test_total_limit_is_40kb_even_when_non_filterable():
    with pytest.raises(c.RecordError, match="> 40000 total"):
        c.validate_record(rec({"text": "x" * 40_000}), 4, non_filterable_keys=["text"])


def test_enhanced_allows_filterable_between_2kb_and_40kb():
    big = {f"t{i}": "x" * 1900 for i in range(15)}  # 28.5 KB filterable, each string under 2 KB
    with pytest.raises(c.RecordError, match="> 2000 .*CLASSIC"):
        c.validate_record(rec(big), 4, index_mode="CLASSIC")
    assert c.validate_record(rec(big), 4, index_mode="ENHANCED")["metadata"]["t14"] == "x" * 1900


def test_enhanced_filterable_limit_is_40kb():
    with pytest.raises(c.RecordError, match="> 40000 .*ENHANCED"):
        c.validate_record(rec({"text": "x" * 41_000}), 4, index_mode="ENHANCED")


def test_total_limit_is_100kb_on_enhanced_40kb_on_classic():
    big = {"text": "x" * 60_000}
    with pytest.raises(c.RecordError, match="> 40000 total .*CLASSIC"):
        c.validate_record(rec(big), 4, non_filterable_keys=["text"], index_mode="CLASSIC")
    assert c.validate_record(rec(big), 4, non_filterable_keys=["text"], index_mode="ENHANCED")
    with pytest.raises(c.RecordError, match="> 100000 total .*ENHANCED"):
        c.validate_record(rec({"text": "x" * 100_000}), 4, non_filterable_keys=["text"], index_mode="ENHANCED")


@pytest.mark.parametrize("mode", [None, "", "BOGUS"])
def test_missing_or_unknown_index_mode_falls_back_to_classic(mode):
    assert c.resolve_index_mode(mode) == "CLASSIC"
    with pytest.raises(c.RecordError, match="CLASSIC"):
        c.validate_record(rec({"text": "x" * 3000}), 4, index_mode=mode)


def test_multibyte_text_counts_utf8_bytes():
    total, filt = c.metadata_sizes({"t": "é" * 1000})  # 2 bytes each in UTF-8
    assert total >= 2000 and filt == total


def test_normalize_drops_null_and_encodes_nested():
    out = c.normalize_metadata({"a": None, "b": {"z": 1, "y": 2}, "c": [1, None, {"q": 1}], "d": True})
    assert out == {"b": '{"y":2,"z":1}', "c": [1, '{"q":1}'], "d": True}


# ---------- batch chunking ----------

def items(n, dim, meta=None):
    # Unit-normalized like real embeddings: components ~1e-2 print with more
    # digits than raw N(0,1) samples, so this is the realistic byte size.
    rng = np.random.default_rng(0)
    v = rng.standard_normal((n, dim)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [c.validate_record({"key": f"doc-{i:06d}", "vector": row, "metadata": meta or {}}, dim)
            for i, row in enumerate(v)]


def test_chunks_never_exceed_500():
    batches = list(c.chunk_items(items(1201, 8)))
    assert [len(b) for b in batches] == [500, 500, 201]


def test_chunks_split_on_bytes_before_count():
    # 3072-dim vectors: 500 of them serialize to ~20 MiB, over an 18 MiB budget.
    its = items(500, 3072)
    batches = list(c.chunk_items(its))
    assert len(batches) == 2
    assert sum(map(len, batches)) == 500
    for b in batches:
        assert c.REQUEST_OVERHEAD_BYTES + sum(c.estimate_item_bytes(i) for i in b) <= c.DEFAULT_TARGET_BYTES


def test_byte_estimate_matches_botocore_serializer(s3v_client):
    """The estimate must not undercount what botocore actually sends."""
    model = s3v_client.meta.service_model
    ser = create_serializer(model.protocol)
    op = model.operation_model("PutVectors")
    for dim, meta in [(1024, {"text": "é chunk " * 200, "n": 1}), (3072, {"src": "s3://amzn-s3-demo-bucket/k"})]:
        batch = items(120, dim, meta)
        body = ser.serialize_to_request(
            {"vectorBucketName": "my-vector-bucket", "indexName": "docs-202610230300", "vectors": batch}, op)["body"]
        est = c.REQUEST_OVERHEAD_BYTES + sum(c.estimate_item_bytes(i) for i in batch)
        assert est >= len(body)
        assert est - len(body) < 0.01 * len(body) + c.REQUEST_OVERHEAD_BYTES


def test_single_oversize_item_raises():
    with pytest.raises(c.RecordError, match="single item"):
        list(c.chunk_items(items(1, 8), max_bytes=100))


def test_rate_limiter_paces_to_rate():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    rl = c.RateLimiter(rate=1000, clock=lambda: t[0], sleep=sleep)
    for _ in range(4):
        rl.acquire(500)  # 2,000 vectors at 1,000/s: first 1,000 free, then ~1 s of waits
    assert sum(slept) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("name,ok", [("docs-202610230300", True), ("ab", False), ("Docs", False),
                                     ("-docs", False), ("docs.v2", True), ("d" * 64, False), ("docs_v2", False)])
def test_index_name_rules(name, ok):
    if ok:
        assert c.check_index_name(name) == name
    else:
        with pytest.raises(ValueError):
            c.check_index_name(name)



def test_zero_vector_rejected_for_cosine_metric():
    """D4: All-zero vectors are rejected when distance_metric is cosine."""
    with pytest.raises(c.RecordError, match="cosine distance does not support vectors with zero norm"):
        c.validate_record({"key": "k1", "vector": [0.0] * 8, "metadata": {"i": 0}}, 8, distance_metric="cosine")


def test_zero_vector_accepted_for_euclidean_metric():
    """D4: All-zero vectors are allowed for euclidean metric."""
    item = c.validate_record({"key": "k1", "vector": [0.0] * 8, "metadata": {"i": 0}}, 8, distance_metric="euclidean")
    assert all(v == 0.0 for v in item["data"]["float32"])


def test_zero_vector_accepted_when_metric_not_known():
    """D4: Zero vectors pass validation when metric is None (unknown)."""
    # When loading without --create-index before GetIndex, the metric might not be known during dry-run
    item = c.validate_record({"key": "k1", "vector": [0.0] * 8, "metadata": {"i": 0}}, 8, distance_metric=None)
    assert all(v == 0.0 for v in item["data"]["float32"])


def test_non_zero_vector_always_valid():
    """D4: Non-zero vectors pass regardless of metric."""
    for metric in ["cosine", "euclidean", None]:
        item = c.validate_record(rec({"i": 1}, dim=8), 8, distance_metric=metric)
        assert item["data"]["float32"] == [0.5] * 8


def test_open_private_creates_owner_only_file(tmp_path):
    import os
    import stat

    import s3v_common as c
    p = tmp_path / "export.jsonl"
    p.write_text("old")
    os.chmod(p, 0o644)
    with c.open_private(str(p), "w") as fh:
        fh.write("new\n")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert p.read_text() == "new\n"
    with c.open_private(str(p), "a") as fh:
        fh.write("more\n")
    assert p.read_text() == "new\nmore\n"


# ---------- filterable string cap: 2 KB per value, both modes ----------

def test_filterable_string_over_2kb_rejected_on_enhanced():
    with pytest.raises(c.RecordError, match="filterable string in 'text' is over 2000 bytes"):
        c.validate_record(rec({"text": "x" * 3000}), 4, index_mode="ENHANCED")


def test_filterable_list_element_over_2kb_rejected_on_enhanced():
    with pytest.raises(c.RecordError, match="'tags'"):
        c.validate_record(rec({"tags": ["ok", "y" * 2500]}), 4, index_mode="ENHANCED")


def test_non_filterable_string_over_2kb_is_fine_on_enhanced():
    assert c.validate_record(rec({"text": "x" * 3000}), 4, non_filterable_keys=["text"], index_mode="ENHANCED")


def test_string_cap_counts_utf8_bytes():
    with pytest.raises(c.RecordError, match="over 2000 bytes"):
        c.validate_record(rec({"t": "\u00e9" * 1001}), 4, index_mode="ENHANCED")  # 2,002 bytes


# ---------- bad records are rejects, not crashes ----------

@pytest.mark.parametrize("bad, match", [
    ("1234", "list of numbers"),
    (["1", "2", "3", "4"], "numbers"),
    ([[1, 2], [3]], "not a flat list|1-D"),
    ([True, False, True, False], "numbers"),
    ([[1, 2, 3, 4]], "1-D"),
    ({"a": 1}, "list of numbers"),
])
def test_bad_vector_shapes_raise_record_error(bad, match):
    with pytest.raises(c.RecordError, match=match):
        c.validate_record({"key": "k", "vector": bad}, 4)


def test_non_dict_metadata_raises_record_error():
    with pytest.raises(c.RecordError, match="metadata must be a JSON object"):
        c.validate_record({"key": "k", "vector": [1, 2, 3, 4], "metadata": ["a"]}, 4)


def test_non_object_record_raises_record_error():
    with pytest.raises(c.RecordError, match="must be a JSON object"):
        c.validate_record([1, 2, 3], 4)


def test_read_jsonl_yields_malformed_lines(tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_bytes(b'{"key": "a", "vector": [1,2,3,4]}\n\n\xff\xfe bad\n{"key": "b", "vector": [1,2')
    got = list(c.read_jsonl(str(p)))
    assert [n for n, _ in got] == [1, 3, 4]
    assert isinstance(got[1][1], c.MalformedLine) and "UTF-8" in got[1][1].reason
    assert isinstance(got[2][1], c.MalformedLine) and "invalid JSON" in got[2][1].reason


# ---------- checkpoint bound to the input file ----------

def test_checkpoint_round_trip_and_binding(tmp_path):
    a, b, ck = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "ck"
    a.write_text("one\ntwo\n")
    b.write_text("one\ntwo\n")  # same bytes, different path
    c.write_checkpoint(str(ck), str(a), 2)
    assert c.read_checkpoint(str(ck), str(a)) == 2
    with pytest.raises(ValueError, match="different input file"):
        c.read_checkpoint(str(ck), str(b))
    a.write_text("one\ntwo\nthree\n")  # input changed size
    with pytest.raises(ValueError, match="different input file"):
        c.read_checkpoint(str(ck), str(a))


def test_old_bare_number_checkpoint_is_refused(tmp_path):
    a, ck = tmp_path / "a.jsonl", tmp_path / "ck"
    a.write_text("x\n")
    ck.write_text("1000")
    with pytest.raises(ValueError, match="not a checkpoint written by this version"):
        c.read_checkpoint(str(ck), str(a))


# ---------- private files ----------

def test_open_private_refuses_symlink(tmp_path):
    import os

    target = tmp_path / "victim"
    target.write_text("keep")
    link = tmp_path / "export.jsonl"
    os.symlink(target, link)
    with pytest.raises(OSError):
        c.open_private(str(link), "w")
    assert target.read_text() == "keep"


def test_atomic_private_leaves_nothing_on_failure_and_replaces_on_success(tmp_path):
    import os
    import stat

    out = tmp_path / "export.jsonl"
    out.write_text("previous complete export")
    with pytest.raises(RuntimeError), c.atomic_private(str(out)) as fh:
        fh.write("half")
        raise RuntimeError("crash")
    assert out.read_text() == "previous complete export"
    assert [p.name for p in tmp_path.iterdir()] == ["export.jsonl"]
    with c.atomic_private(str(out)) as fh:
        fh.write("new\n")
    assert out.read_text() == "new\n" and stat.S_IMODE(os.stat(out).st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["export.jsonl"]
