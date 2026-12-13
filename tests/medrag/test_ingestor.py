from pathlib import Path
from types import SimpleNamespace

from src.projects.medrag.ingestor import MedRAGIngestor


class DummyDocument:
    def __init__(self, metadata):
        self.metadata = metadata


def test_enrich_metadata_maps_pubmed_documents():
    ingestor = MedRAGIngestor(config=None)  # type: ignore[arg-type]
    doc = DummyDocument({"source": "pubmed", "query": "hypertension management guideline"})

    enriched = ingestor.enrich_metadata([doc])[0]

    assert enriched.metadata["source_org"] == "PubMed"
    assert enriched.metadata["evidence_type"] == "research_abstract"
    assert enriched.metadata["specialty"] == "cardiology"


def test_enrich_metadata_maps_fda_labels():
    ingestor = MedRAGIngestor(config=None)  # type: ignore[arg-type]
    doc = DummyDocument({"source_file": "FDA_metformin_label.pdf"})

    enriched = ingestor.enrich_metadata([doc])[0]

    assert enriched.metadata["source_org"] == "FDA"
    assert enriched.metadata["evidence_type"] == "drug_label"
    assert enriched.metadata["specialty"] == "endocrinology"


def test_load_guideline_pdfs_respects_zero_limit(monkeypatch, tmp_path: Path):
    guideline_dir = tmp_path / "guidelines"
    guideline_dir.mkdir()
    (guideline_dir / "WHO_BP.pdf").write_bytes(b"fake pdf")
    monkeypatch.setenv("MAX_GUIDELINE_FILES", "0")

    ingestor = MedRAGIngestor(config=SimpleNamespace(data_dir=tmp_path))

    docs = ingestor._load_guideline_pdfs()

    assert docs == []


def test_load_and_parse_includes_bootstrap_documents(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PUBMED_ENABLED", "false")
    monkeypatch.setenv("MEDRAG_INCLUDE_BOOTSTRAP", "true")

    ingestor = MedRAGIngestor(config=SimpleNamespace(data_dir=tmp_path))

    docs = ingestor.load_and_parse()

    titles = {doc.metadata["title"] for doc in docs}
    assert "Type 2 diabetes first-line therapy overview" in titles
    assert "Why medical guidance should include a disclaimer" in titles


PAGE = "WHO recommends starting treatment at 140/90 mmHg for confirmed hypertension. " * 5


def _config(tmp_path):
    from src.core.base import MetadataField, ProjectConfig

    return ProjectConfig(
        name="medrag",
        collection_name="c",
        system_prompt="p",
        disclaimer="d",
        data_dir=tmp_path,
        metadata_fields=[MetadataField(name="source_org", type="str", description="org")],
        golden_dataset_path=tmp_path / "golden.json",
        safeguard_policy="policy",
    )


def test_guideline_parse_is_cached_and_reused_without_api_key(monkeypatch, tmp_path):
    from llama_index.core.schema import Document

    guideline_dir = tmp_path / "guidelines"
    guideline_dir.mkdir()
    (guideline_dir / "WHO_BP.pdf").write_bytes(b"%PDF-1.4 fake")
    calls = []

    class _FakeParser:
        def load_data(self, path):
            calls.append(path)
            return [Document(text=PAGE, metadata={"file_path": "C:/Users/me/x.pdf"})]

    ingestor = MedRAGIngestor(_config(tmp_path))
    monkeypatch.setattr(MedRAGIngestor, "_build_parser", staticmethod(lambda: _FakeParser()))
    first = ingestor._load_guideline_pdfs()

    def _no_parser():
        raise AssertionError("parser must not be built when the cache exists")

    monkeypatch.setattr(MedRAGIngestor, "_build_parser", staticmethod(_no_parser))
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY", raising=False)
    second = ingestor._load_guideline_pdfs()

    assert len(calls) == 1
    assert [doc.text for doc in second] == [doc.text for doc in first] == [PAGE]
    assert second[0].metadata["source_file"] == "WHO_BP.pdf"
    cache_files = list((tmp_path / "parsed_cache").glob("WHO_BP-*.json"))
    assert len(cache_files) == 1
    assert "C:/Users" not in cache_files[0].read_text()


def test_changed_pdf_misses_the_cache(monkeypatch, tmp_path):
    from llama_index.core.schema import Document

    guideline_dir = tmp_path / "guidelines"
    guideline_dir.mkdir()
    pdf = guideline_dir / "WHO_BP.pdf"
    pdf.write_bytes(b"version one")
    calls = []

    class _FakeParser:
        def load_data(self, path):
            calls.append(path)
            return [Document(text=PAGE)]

    monkeypatch.setattr(MedRAGIngestor, "_build_parser", staticmethod(lambda: _FakeParser()))
    ingestor = MedRAGIngestor(_config(tmp_path))
    ingestor._load_guideline_pdfs()
    pdf.write_bytes(b"version two")
    ingestor._load_guideline_pdfs()

    assert len(calls) == 2


def test_empty_parse_is_skipped_and_not_cached(monkeypatch, tmp_path):
    from llama_index.core.schema import Document

    guideline_dir = tmp_path / "guidelines"
    guideline_dir.mkdir()
    (guideline_dir / "WHO_BP.pdf").write_bytes(b"%PDF-1.4 fake")

    class _FailedParser:
        def load_data(self, path):
            return [Document(text="")]

    monkeypatch.setattr(MedRAGIngestor, "_build_parser", staticmethod(lambda: _FailedParser()))

    assert MedRAGIngestor(_config(tmp_path))._load_guideline_pdfs() == []
    assert not list((tmp_path / "parsed_cache").glob("*.json"))


def test_empty_cache_file_is_ignored(monkeypatch, tmp_path):
    from llama_index.core.schema import Document

    from src.projects.medrag.ingestor import _cache_path

    guideline_dir = tmp_path / "guidelines"
    guideline_dir.mkdir()
    pdf = guideline_dir / "WHO_BP.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cache = _cache_path(pdf, tmp_path / "parsed_cache")
    cache.parent.mkdir()
    cache.write_text("[]")

    class _Parser:
        def load_data(self, path):
            return [Document(text=PAGE)]

    monkeypatch.setattr(MedRAGIngestor, "_build_parser", staticmethod(lambda: _Parser()))

    docs = MedRAGIngestor(_config(tmp_path))._load_guideline_pdfs()

    assert [doc.text for doc in docs] == [PAGE]
    assert len(cache.read_text()) > 100  # replaced with the good parse


def _parse_result(status="COMPLETED", pages=None, error=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        job=SimpleNamespace(id="job-1", status=status, error_message=error),
        markdown=SimpleNamespace(pages=pages or []) if pages is not None else None,
    )


def _page(number, markdown="", success=True):
    from types import SimpleNamespace

    return SimpleNamespace(page_number=number, markdown=markdown, success=success)


class _FakeLlamaCloud:
    def __init__(self, result):
        from types import SimpleNamespace

        self.calls = []
        self.parsing = SimpleNamespace(parse=self._parse)
        self._result = result

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self._result


def test_llama_cloud_parser_returns_one_document_per_parsed_page(tmp_path):
    from src.projects.medrag.ingestor import LlamaCloudParser

    pdf = tmp_path / "WHO_BP.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    client = _FakeLlamaCloud(
        _parse_result(pages=[_page(1, "# Title"), _page(2, success=False), _page(3, "  ")])
    )

    docs = LlamaCloudParser("key", tier="cost_effective", client=client).load_data(str(pdf))

    assert [(d.text, d.metadata["page"]) for d in docs] == [("# Title", 1)]
    call = client.calls[0]
    assert call["tier"] == "cost_effective" and call["expand"] == ["markdown"]
    assert call["upload_file"][0] == "WHO_BP.pdf"


def test_llama_cloud_parser_raises_with_the_job_error(tmp_path):
    import pytest

    from src.projects.medrag.ingestor import LlamaCloudParser

    pdf = tmp_path / "WHO_BP.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    client = _FakeLlamaCloud(_parse_result(status="FAILED", error="out of credits"))

    with pytest.raises(RuntimeError, match="FAILED: out of credits"):
        LlamaCloudParser("key", client=client).load_data(str(pdf))


def test_llama_cloud_client_is_built_from_the_sdk():
    from src.projects.medrag.ingestor import LlamaCloudParser

    parser = LlamaCloudParser("llx-test")
    assert hasattr(parser._client, "parsing")
