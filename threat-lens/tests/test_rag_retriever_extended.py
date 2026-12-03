"""Extended tests for threat-lens app/rag_retriever.py."""

from __future__ import annotations

import pytest

from app.rag_retriever import THREAT_INTEL_CORPUS, ThreatIntelRetriever


class TestThreatIntelRetrieverExtended:
    def test_corpus_non_empty(self) -> None:
        assert len(THREAT_INTEL_CORPUS) > 0

    def test_corpus_entries_have_id(self) -> None:
        for entry in THREAT_INTEL_CORPUS:
            assert "id" in entry

    def test_corpus_entries_have_text(self) -> None:
        for entry in THREAT_INTEL_CORPUS:
            assert "text" in entry

    def test_initial_index_is_none(self) -> None:
        retriever = ThreatIntelRetriever()
        assert retriever._index is None

    def test_build_index_sets_index(self) -> None:
        retriever = ThreatIntelRetriever()
        retriever.build_index()
        assert retriever._index is not None

    def test_index_shape_matches_corpus(self) -> None:
        retriever = ThreatIntelRetriever()
        retriever.build_index()
        assert retriever._index.shape[0] == len(THREAT_INTEL_CORPUS)

    def test_vocab_non_empty_after_build(self) -> None:
        retriever = ThreatIntelRetriever()
        retriever.build_index()
        assert len(retriever._vocab) > 0

    def test_search_returns_list(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("dos attack", top_k=3)
        assert isinstance(results, list)

    def test_search_returns_top_k(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("network scan", top_k=2)
        assert len(results) == 2

    def test_search_result_has_id(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("exploit", top_k=1)
        assert "id" in results[0]

    def test_search_result_has_text(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("exploit", top_k=1)
        assert "text" in results[0]

    def test_search_result_has_similarity(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("exploit", top_k=1)
        assert "similarity" in results[0]

    def test_similarity_between_zero_and_one(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("brute force", top_k=3)
        for r in results:
            assert 0.0 <= r["similarity"] <= 1.0

    def test_retrieve_alias_matches_search(self) -> None:
        retriever = ThreatIntelRetriever()
        s1 = retriever.search("dos", top_k=2)
        retriever2 = ThreatIntelRetriever()
        s2 = retriever2.retrieve("dos", top_k=2)
        assert len(s1) == len(s2)
        assert s1[0]["id"] == s2[0]["id"]

    def test_search_builds_index_lazily(self) -> None:
        retriever = ThreatIntelRetriever()
        assert retriever._index is None
        retriever.search("test", top_k=1)
        assert retriever._index is not None

    def test_top_k_one_returns_one(self) -> None:
        retriever = ThreatIntelRetriever()
        results = retriever.search("log4j", top_k=1)
        assert len(results) == 1

    def test_cve_log4shell_in_corpus(self) -> None:
        ids = [e["id"] for e in THREAT_INTEL_CORPUS]
        assert "CVE-2021-44228" in ids

    def test_mitre_dos_in_corpus(self) -> None:
        ids = [e["id"] for e in THREAT_INTEL_CORPUS]
        assert "MITRE-T1498" in ids
