"""The README's Python snippets run as written (with the scripts directory on
the path, which pytest's `pythonpath` setting gives them) against fakes."""
from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest
from conftest import FakeSSM

README = Path(__file__).resolve().parent.parent / "README.md"
POINTER = "/vectors/docs/active"
INDEX = "docs-202610230300"


def run_snippet(block: str, tmp_path: Path) -> dict:
    """Run a snippet as a script file, the way a reader would."""
    path = tmp_path / "snippet.py"
    path.write_text(block, encoding="utf-8")
    return runpy.run_path(str(path))


def python_blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


class FakeSession:
    def __init__(self, ssm, s3v):
        self.clients = {"ssm": ssm, "s3vectors": s3v, "bedrock-runtime": object()}

    def client(self, name, **kw):
        return self.clients[name]


@pytest.fixture
def aws(fake_s3v, monkeypatch):
    import boto3

    fake_s3v.add_index(INDEX, dimension=2, vectors={"k1": {"data": [1.0, 0.0],
                                                           "metadata": {"text": "hello", "tenant": "acme"}}})
    ssm = FakeSSM({POINTER: INDEX})
    monkeypatch.setattr(boto3, "Session", lambda **kw: FakeSession(ssm, fake_s3v))
    return fake_s3v


def test_readme_has_a_snippet_for_each_retriever():
    blocks = python_blocks()
    assert any("PointerAwareS3Vectors" in b for b in blocks)
    assert any("PointerAwareRetriever" in b for b in blocks)


def test_langchain_snippet_runs_as_written(aws, monkeypatch, tmp_path):
    import langchain_aws

    class Emb:
        def __init__(self, **kw):
            pass

        def embed_query(self, text):
            return [1.0, 0.0]

    monkeypatch.setattr(langchain_aws, "BedrockEmbeddings", Emb)
    block = next(b for b in python_blocks() if "PointerAwareS3Vectors" in b)
    ns = run_snippet(block, tmp_path)
    docs = ns["retriever"].invoke("how do I rotate keys")
    assert [d.page_content for d in docs] == ["hello"]


def test_llamaindex_snippet_runs_as_written(aws, monkeypatch, tmp_path):
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.embeddings import bedrock

    monkeypatch.setattr(bedrock, "BedrockEmbedding", lambda **kw: MockEmbedding(embed_dim=2))
    block = next(b for b in python_blocks() if "PointerAwareRetriever" in b)
    ns = run_snippet(block, tmp_path)
    assert [n.node.get_content() for n in ns["nodes"]] == ["hello"]
