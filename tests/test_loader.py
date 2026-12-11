import io
import json

import load_s3vectors as L
import pytest
from botocore.stub import ANY, Stubber


def records(n, dim=4, meta=None):
    for i in range(n):
        yield i + 1, {"key": f"k{i:04d}", "vector": [0.25 * (j + 1) for j in range(dim)], "metadata": meta or {"i": i}}


def test_put_vectors_request_shape_and_counts(s3v_client):
    stub = Stubber(s3v_client)
    for n in (500, 500, 7):
        stub.add_response("put_vectors", {},
                          {"vectorBucketName": "my-vector-bucket", "indexName": "docs-v1", "vectors": ANY})
    with stub:
        ld = L.Loader(s3v_client, "my-vector-bucket", "docs-v1", rate=0)
        stats = L.load(records(1007), ld, 4, [])
    stub.assert_no_pending_responses()
    assert stats.written == 1007 and stats.calls == 3 and stats.last_line == 1007


def test_invalid_records_go_to_rejects_not_the_api(s3v_client):
    stub = Stubber(s3v_client)
    stub.add_response("put_vectors", {}, {"vectorBucketName": "b" * 3, "indexName": "idx", "vectors": ANY})
    rej = io.StringIO()
    recs = [(1, {"key": "ok", "vector": [1, 2, 3, 4]}),
            (2, {"key": "short", "vector": [1, 2]}),
            (3, {"key": "big", "vector": [1, 2, 3, 4], "metadata": {"text": "x" * 2500}})]
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, rejects_fh=rej)
        stats = L.load(iter(recs), ld, 4, [])
    assert stats.written == 1 and stats.rejected == 2
    reasons = [json.loads(l)["reason"] for l in rej.getvalue().splitlines()]
    assert "dimension 2 != index dimension 4" in reasons[0]
    assert "filterable metadata" in reasons[1]


def test_service_unavailable_halves_the_batch(s3v_client):
    stub = Stubber(s3v_client)
    stub.add_client_error("put_vectors", "ServiceUnavailableException", "Currently unable to handle the request", 503)
    stub.add_response("put_vectors", {})
    stub.add_response("put_vectors", {})
    slept = []
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, sleep=slept.append)
        stats = L.load(records(400), ld, 4, [])
    assert stats.written == 400 and stats.splits == 1 and slept == [1.0]


def test_service_unavailable_gives_up_after_limit(s3v_client):
    from botocore.exceptions import ClientError

    stub = Stubber(s3v_client)
    for _ in range(10):
        stub.add_client_error("put_vectors", "ServiceUnavailableException", "x", 503)
    with stub, pytest.raises(ClientError):
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, sleep=lambda s: None, max_unavailable_retries=2)
        L.load(records(1), ld, 4, [])


def test_validation_exception_bisects_to_the_bad_record(s3v_client):
    # 4 records; the service rejects any batch containing k0002.
    stub = Stubber(s3v_client)
    stub.add_client_error("put_vectors", "ValidationException", "metadata too large", 400)  # [0..3]
    stub.add_response("put_vectors", {})                                                    # [0,1]
    stub.add_client_error("put_vectors", "ValidationException", "metadata too large", 400)  # [2,3]
    stub.add_client_error("put_vectors", "ValidationException", "metadata too large", 400)  # [2]
    stub.add_response("put_vectors", {})                                                    # [3]
    rej = io.StringIO()
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, rejects_fh=rej)
        stats = L.load(records(4), ld, 4, [])
    stub.assert_no_pending_responses()
    assert stats.written == 3 and stats.rejected == 1
    assert json.loads(rej.getvalue())["key"] == "k0002"


def test_throttling_is_left_to_botocore_retry_config():
    client = L.make_client("us-east-1")
    assert client.meta.config.retries["mode"] == "adaptive"
    assert client.meta.config.retries["total_max_attempts"] == 10


def test_resume_skips_written_lines(fake_s3v):
    fake_s3v.add_index("docs-v1", dimension=4)
    ld = L.Loader(fake_s3v, "bbb", "docs-v1", rate=0)
    stats = L.load(records(1200), ld, 4, [], start_after=1000)
    assert stats.written == 200
    assert min(fake_s3v.indexes["docs-v1"]["vectors"]) == "k1000"


def test_rerun_is_idempotent_by_key(fake_s3v):
    fake_s3v.add_index("docs-v1", dimension=4)
    for _ in range(2):
        L.load(records(600), L.Loader(fake_s3v, "bbb", "docs-v1", rate=0), 4, [])
    assert len(fake_s3v.indexes["docs-v1"]["vectors"]) == 600


def test_ensure_index_creates_with_non_filterable(fake_s3v):
    info = L.ensure_index(fake_s3v, "bbb", "docs-v1", 1024, "cosine", ["text"])
    assert info["dimension"] == 1024
    assert info["metadataConfiguration"]["nonFilterableMetadataKeys"] == ["text"]
    # second call finds it and does not create again
    L.ensure_index(fake_s3v, "bbb", "docs-v1", 1024, "cosine", ["text"])
    assert [n for n, _ in fake_s3v.calls].count("create_index") == 1


def test_cli_dry_run(tmp_path):
    src = tmp_path / "in.jsonl"
    with open(src, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for _, r in records(3))
        fh.write(json.dumps({"key": "bad", "vector": [1.0]}) + "\n")
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx", "--dimension", "4",
                 "--dry-run", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 1
    assert "bad" in (tmp_path / "rej.jsonl").read_text()


def test_cli_dry_run_exits_1_on_rejects(tmp_path):
    """D2: --dry-run exits 1 when records are rejected."""
    src = tmp_path / "in.jsonl"
    with open(src, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for _, r in records(3))
        fh.write(json.dumps({"key": "bad", "vector": [1.0]}) + "\n")
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx", "--dimension", "4",
                 "--dry-run", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 1
    assert "bad" in (tmp_path / "rej.jsonl").read_text()


def test_cli_dry_run_exits_0_on_all_valid(tmp_path):
    """D2: --dry-run exits 0 when all records are valid."""
    src = tmp_path / "in.jsonl"
    with open(src, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for _, r in records(10, dim=4))
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx", "--dimension", "4",
                 "--dry-run", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 0


def test_systematic_validation_error_aborts_after_n_singles(s3v_client):
    # Every call fails with the same message: a request-wide problem. Without
    # the cap the loader would make ~2n-1 calls and reject everything.
    stub = Stubber(s3v_client)
    for _ in range(200):
        stub.add_client_error("put_vectors", "ValidationException", "Invalid index configuration", 400)
    rej = io.StringIO()
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, rejects_fh=rej, max_consecutive_rejects=5)
        with pytest.raises(L.SystematicRejectError, match="5 consecutive records.*Invalid index configuration"):
            L.load(records(64), ld, 4, [])
    assert ld.stats.rejected == 5 and ld.stats.written == 0
    assert ld.stats.calls < 20


def test_a_success_resets_the_streak(s3v_client):
    stub = Stubber(s3v_client)
    # batch of 4 -> [0,1] -> [0] bad, [1] bad -> [2,3] ok
    for _ in range(4):
        stub.add_client_error("put_vectors", "ValidationException", "x", 400)
    stub.add_response("put_vectors", {})
    # second batch of 4: same shape. Two rejects, a success, two rejects.
    for _ in range(4):
        stub.add_client_error("put_vectors", "ValidationException", "x", 400)
    stub.add_response("put_vectors", {})
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, max_consecutive_rejects=3)
        stats = L.load(records(8), ld, 4, [], max_count=4)
    stub.assert_no_pending_responses()
    assert stats.rejected == 4 and stats.written == 4


def test_cli_returns_2_on_systematic_rejects(tmp_path, monkeypatch, fake_s3v):
    from conftest import client_error

    fake_s3v.add_index("idx", dimension=4)

    def always_bad(**kw):
        raise client_error("ValidationException", "PutVectors")

    fake_s3v.put_vectors = always_bad
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = tmp_path / "in.jsonl"
    with open(src, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for _, r in records(50))
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx",
                 "--max-vectors-per-second", "0", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 2
    assert len((tmp_path / "rej.jsonl").read_text().splitlines()) == 20



@pytest.mark.parametrize("fmt", [
    "Invalid record for key 'bad{i:02d}': vector must have length 8",
    "something the service says in a format we have never seen {i}",
    "x",
])
def test_streak_does_not_depend_on_the_message_format(s3v_client, fmt):
    """Counted by our own classification (single-record ValidationException),
    so any message text, with or without the key, trips the guard."""
    stub = Stubber(s3v_client)
    for i in range(100):
        stub.add_client_error("put_vectors", "ValidationException", fmt.format(i=i), 400)
    with stub:
        ld = L.Loader(s3v_client, "bbb", "idx", rate=0, max_consecutive_rejects=20)
        with pytest.raises(L.SystematicRejectError, match="20 consecutive records"):
            L.load(records(25, dim=4), ld, 4, [])
    assert ld.stats.rejected == 20 and ld.stats.written == 0
    assert ld.stats.calls == 41


def _write_big_filterable(tmp_path, n=3, size=10_000):
    src = tmp_path / "in.jsonl"
    with open(src, "w") as fh:
        fh.writelines(json.dumps({"key": f"k{i}", "vector": [0.5] * 4, "metadata": {f"t{j}": "x" * 1500 for j in range(size // 1500)}}) + "\n" for i in range(n))
    return src


def test_cli_reads_index_mode_from_get_index(tmp_path, monkeypatch, fake_s3v):
    """GetIndex (mocked) says ENHANCED: 10 KB filterable metadata is accepted."""
    fake_s3v.add_index("idx", dimension=4, index_mode="ENHANCED")
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = _write_big_filterable(tmp_path)
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx",
                 "--max-vectors-per-second", "0", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 0
    assert len(fake_s3v.indexes["idx"]["vectors"]) == 3


@pytest.mark.parametrize("mode", ["CLASSIC", None])
def test_cli_classic_or_missing_index_mode_rejects_over_2kb(tmp_path, monkeypatch, fake_s3v, mode):
    fake_s3v.add_index("idx", dimension=4, index_mode=mode)
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = _write_big_filterable(tmp_path)
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx",
                 "--max-vectors-per-second", "0", "--rejects", str(tmp_path / "rej.jsonl")])
    assert rc == 1
    assert not fake_s3v.indexes["idx"]["vectors"]


def test_cli_dry_run_index_mode_flag(tmp_path):
    src = _write_big_filterable(tmp_path)
    args = ["--input", str(src), "--bucket", "bbb", "--index", "idx", "--dimension", "4", "--dry-run",
            "--rejects", str(tmp_path / "rej.jsonl")]
    assert L.main(args) == 1
    assert L.main(args + ["--index-mode", "ENHANCED"]) == 0


def test_rejects_non_filterable_key_name_over_63_chars(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text("")
    with pytest.raises(SystemExit) as e:
        L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx", "--dimension", "4",
                "--dry-run", "--non-filterable-key", "k" * 64])
    assert "63 characters" in str(e.value)
