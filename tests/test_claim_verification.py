from __future__ import annotations

from copy import deepcopy
import json

from langchain_core.documents import Document

from backend import rag_graph
from backend.claim_verification import (
    _is_verifiable_evidence_excerpt,
    _claim_evidence_anchor_reason,
    _metric_family,
    _metric_evidence_alignment_reason,
    _overall_verdict,
    _normalise_search_batches,
    _canonical_identifier,
    _source_identity,
    _normalise_paper_title,
    _assessment_prompt,
    _publication_source_type,
    _validate_scope,
    _build_search_queries,
    _build_document_evidence,
    _extract_requested_study_targets,
    _requested_study_match_score,
    _build_requested_study_coverage,
    _study_target_query_phrase,
    _normalise_search_result_title,
    _requested_source_title,
    _infer_target_document_title,
    _fallback_claim_scope_from_documents,
    _matches_original_paper,
    _scope_prompt,
    _detect_secondary_source,
    _named_scope_anchors,
    run_claim_verification,
)


CLAIM = (
    "On Dataset Y, Model X version 2 achieved 92% accuracy under protocol P, "
    "exceeding Baseline Z by four percentage points."
)
ORIGINAL_PASSAGE = (
    "The paper reports: On Dataset Y, Model X version 2 achieved 92% accuracy under "
    "protocol P, exceeding Baseline Z by four percentage points."
)
SUPPORT_PASSAGE = (
    "An independent evaluation on Dataset Y found that Model X version 2 achieved "
    "92% accuracy under protocol P, exceeding Baseline Z by four percentage points."
)
CONTRADICTION_PASSAGE = (
    "A follow-up evaluation on Dataset Y found that Model X version 2 achieved "
    "78% accuracy under protocol P, below Baseline Z by six percentage points."
)


def _document() -> Document:
    return Document(
        page_content=(
            "Paper X. arXiv:2601.00001. Dataset Y. Model X version 2. Accuracy. "
            "Baseline Z. Protocol P.\n\n" + ORIGINAL_PASSAGE
        ),
        metadata={
            "title": "Paper X",
            "source": "paper-x.pdf",
            "page_number": 3,
            "section_title": "4. Experimental results",
            "element_type": "Text",
            "chunk_index": 7,
        },
    )


def _scope_payload() -> dict:
    return {
        "claim_found": True,
        "claim_text": CLAIM,
        "paper_title": "Paper X",
        "paper_identifiers": ["arXiv:2601.00001"],
        "dataset": "Dataset Y",
        "model_or_method": "Model X",
        "model_version": "version 2",
        "metric": "92% accuracy",
        "baseline_or_comparator": "Baseline Z",
        "conditions": "under protocol P",
        "time_scope": None,
        "original_source_excerpt": ORIGINAL_PASSAGE,
        "subclaims": [
            {"id": "C1", "text": "Model X version 2 achieved 92% accuracy on Dataset Y."},
            {"id": "C2", "text": "Model X version 2 exceeded Baseline Z by four percentage points under protocol P."},
        ],
    }


def _assessment_payload(
    assessments: list[dict] | None = None,
    subclaims: list[dict] | None = None,
) -> dict:
    return {
        "verdict": "supported",
        "summary": "Model assessment summary; the code derives the final verdict independently.",
        "evidence_assessments": assessments or [],
        "subclaim_assessments": subclaims or [],
        "limitations": ["Only the returned source records were inspected."],
    }


class _FakeModel:
    def __init__(self, payload):
        self.payload = payload
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        if isinstance(self.payload, Exception):
            raise self.payload
        return deepcopy(self.payload)


def _run(
    *,
    scope=None,
    assessments=None,
    subclaims=None,
    search_results=None,
    raw_content=True,
    qdrant_docs=None,
    qdrant_error=None,
    qdrant_collection_exists=True,
    tavily_error=None,
    available_documents=None,
    session_id="session-claim-123",
    user_query=None,
    semantic_audit=None,
    disable_semantic_audit=False,
):
    captured = {
        "qdrant_calls": [],
        "tavily_calls": [],
        "scope_model": None,
        "assessment_model": None,
        "semantic_audit_model": None,
        "tavily_api_key": None,
    }
    document = _document()
    qdrant_docs = [document] if qdrant_docs is None else qdrant_docs

    def fake_qdrant_search(*, query, session_id, k, source_title=None):
        captured["qdrant_calls"].append({
            "query": query,
            "session_id": session_id,
            "k": k,
            "source_title": source_title,
        })
        if qdrant_error:
            raise qdrant_error
        return list(qdrant_docs)

    scope_model = _FakeModel(_scope_payload() if scope is None else scope)
    assessment_model = _FakeModel(
        _assessment_payload(assessments, subclaims)
    )
    captured["scope_model"] = scope_model
    captured["assessment_model"] = assessment_model

    class _AutoConfirmSemanticAudit:
        def __init__(self):
            self.messages = []

        def invoke(self, messages):
            self.messages.append(messages)
            marker = "Audit candidates JSON:\\n"
            prompt = messages[-1]["content"]
            if marker not in prompt:
                raise AssertionError("semantic audit prompt did not include candidate rows")
            candidates = json.loads(prompt.split(marker, 1)[1])
            return {
                "all_pairs_reviewed": True,
                "assessments": [
                    {
                        "pair_id": item["pair_id"],
                        "status": "confirmed",
                        "reason": "The exact passage entails the proposed relationship.",
                    }
                    for item in candidates
                ],
            }

    if disable_semantic_audit:
        semantic_audit_model = None
    elif semantic_audit is None:
        semantic_audit_model = _AutoConfirmSemanticAudit()
    else:
        semantic_audit_model = _FakeModel(semantic_audit)
    captured["semantic_audit_model"] = semantic_audit_model

    default_results = [{
        "title": "Independent replication of Model X",
        "url": "https://ieeexplore.ieee.org/document/123456",
        "content": "The abstract describes an independent evaluation on Dataset Y.",
        "raw_content": SUPPORT_PASSAGE if raw_content else "",
        "published_date": "2026-08-12",
        "score": 0.92,
    }]
    results = default_results if search_results is None else search_results

    class FakeTavily:
        def search(self, query, *, search_depth, max_results, include_raw_content):
            captured["tavily_calls"].append({
                "query": query,
                "search_depth": search_depth,
                "max_results": max_results,
                "include_raw_content": include_raw_content,
            })
            if tavily_error:
                raise tavily_error
            return {"results": deepcopy(results)}

    def tavily_factory(*, api_key):
        captured["tavily_api_key"] = api_key
        if tavily_error == "constructor":
            raise RuntimeError("simulated Tavily client failure")
        return FakeTavily()

    user_query = user_query or f"Check whether the following Paper X claim still holds: {CLAIM}"
    state = {
        "messages": [],
        "original_query": user_query,
        "query": "rewritten phrase must not replace original claim",
        "available_documents": (
            ["Paper X"] if available_documents is None else available_documents
        ),
        "session_id": session_id,
    }
    result = run_claim_verification(
        state,
        claim_extraction_llm=scope_model,
        assessment_llm=assessment_model,
        semantic_audit_llm=semantic_audit_model,
        tavily_client_factory=tavily_factory,
        tavily_api_key="test-key",
        qdrant_search=fake_qdrant_search,
        qdrant_collection_exists=lambda active_session: qdrant_collection_exists,
        dedupe_docs=rag_graph._dedupe_docs,
        document_manifest_builder=rag_graph._build_document_citation_manifest,
        group_docs_for_citations=rag_graph._group_docs_for_citations,
        external_manifest_builder=rag_graph._build_external_citation_manifest,
    )
    return result, captured


def _model_evidence(
    evidence_id="W1",
    *,
    relationship="supports",
    quote=SUPPORT_PASSAGE,
    subclaim_ids=None,
    directness="direct",
    study_design="experimental",
    population_excerpt="",
    methodology_excerpt="",
):
    return {
        "evidence_id": evidence_id,
        "relationship": relationship,
        "directness": directness,
        "subclaim_ids": ["C1", "C2"] if subclaim_ids is None else subclaim_ids,
        "evidence_excerpt": quote,
        "assessment": "This model-supplied explanation must never be displayed as verified evidence.",
        "population_excerpt": population_excerpt,
        "methodology_excerpt": methodology_excerpt,
        "study_design": study_design,
    }


def test_claim_evidence_anchor_checks_reject_changed_values_and_preserve_contradictory_direction():
    assert _claim_evidence_anchor_reason(
        "Model X version 2 achieved 92% accuracy on Dataset Y.",
        "An independent evaluation on Dataset Y found that Model X version 2 achieved "
        "91% accuracy under protocol P.",
        "supports",
    ) is not None
    assert _claim_evidence_anchor_reason(
        "Model X version 2 exceeded Baseline Z by four percentage points under protocol P.",
        "A follow-up evaluation on Dataset Y found that Model X version 2 achieved "
        "78% accuracy under protocol P, below Baseline Z by six percentage points.",
        "contradicts",
    ) is None


def test_claim_verdict_requires_second_semantic_confirmation():
    result, _ = _run(
        assessments=[_model_evidence(subclaim_ids=["C1"])],
        semantic_audit={
            "all_pairs_reviewed": True,
            "assessments": [{
                "pair_id": "W1::C1",
                "status": "rejected",
                "reason": "The passage does not establish this exact proposition.",
            }],
        },
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["quote_verified"] is True
    assert web_row["verdict_eligible"] is False
    assert web_row["semantic_audit_status"] == "rejected"
    assert result["claim_coverage"]["semantic_audit_status"] == "completed_with_exclusions"
    assert result["claim_verdict_code"] == "inconclusive"


def test_incomplete_semantic_audit_fails_closed_for_all_candidate_pairs():
    result, _ = _run(
        assessments=[_model_evidence(subclaim_ids=["C1"])],
        semantic_audit={"all_pairs_reviewed": False, "assessments": []},
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["quote_verified"] is True
    assert web_row["verdict_eligible"] is False
    assert web_row["semantic_audit_status"] == "incomplete"
    assert result["claim_coverage"]["semantic_audit_status"] == "incomplete"
    assert result["claim_verdict_code"] == "inconclusive"


def test_claim_verification_fails_closed_when_semantic_auditor_is_unavailable():
    result, _ = _run(
        assessments=[_model_evidence(subclaim_ids=["C1"])],
        disable_semantic_audit=True,
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["verdict_eligible"] is False
    assert result["claim_coverage"]["semantic_audit_status"] == "unavailable"
    assert result["claim_verdict_code"] == "inconclusive"


def test_supporting_claim_cannot_change_numeric_value_even_with_an_exact_quote():
    incorrect_support = (
        "An independent evaluation on Dataset Y found that Model X version 2 achieved "
        "91% accuracy under protocol P, exceeding Baseline Z by four percentage points."
    )
    result, _ = _run(
        search_results=[{
            "title": "Independent evaluation of Model X",
            "url": "https://ieeexplore.ieee.org/document/123456",
            "content": "Independent evaluation on Dataset Y.",
            "raw_content": incorrect_support,
            "published_date": "2026-08-12",
        }],
        assessments=[_model_evidence(quote=incorrect_support, subclaim_ids=["C1"])],
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["quote_verified"] is True
    assert web_row["verdict_eligible"] is False
    assert "numeric value" in web_row["verdict_eligibility_reason"]
    assert result["claim_verdict_code"] == "inconclusive"


def test_claim_verification_retrieves_original_passage_and_focused_claim_from_same_session():
    result, captured = _run(
        assessments=[_model_evidence()],
        subclaims=[
            {"subclaim_id": "C1", "verdict": "supported", "evidence_ids": ["W1"], "summary": "C1 is independently supported."},
            {"subclaim_id": "C2", "verdict": "supported", "evidence_ids": ["W1"], "summary": "C2 is independently supported."},
        ],
    )

    assert len(captured["qdrant_calls"]) == 2
    assert captured["qdrant_calls"][0]["session_id"] == "session-claim-123"
    assert captured["qdrant_calls"][0]["query"].startswith("Check whether")
    assert CLAIM in captured["qdrant_calls"][1]["query"]
    assert all(call["k"] == 8 for call in captured["qdrant_calls"])
    assert result["claim_scope"]["claim_text"] == CLAIM
    assert result["claim_scope"]["dataset"] == "Dataset Y"
    assert result["claim_scope"]["model_version"] == "version 2"
    assert result["claim_scope"]["metric"] == "92% accuracy"
    assert result["claim_scope"]["baseline_or_comparator"] == "Baseline Z"
    assert result["claim_scope"]["original_source_found"] is True
    assert result["claim_scope"]["original_source_evidence_ids"] == ["S1"]
    assert result["claim_verdict_code"] == "supported"
    supporting_row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    )
    assert "assessment model classified" in supporting_row["assessment"]
    assert "manual inspection" in supporting_row["assessment"]
    assert "model-supplied explanation" not in supporting_row["assessment"]
    assert [item["verdict"] for item in result["claim_subclaim_outcomes"]] == [
        "supported", "supported"
    ]
    assert result["claim_document_manifest"][0]["citation_id"] == "S1"
    assert result["claim_external_manifest"][0]["citation_id"] == "W1"
    assert result["claim_evidence_matrix"][0]["relationship"] == "original_source"
    assert result["claim_evidence_matrix"][0]["verdict_eligible"] is False
    assert result["claim_evidence_matrix"][1]["relationship"] == "supports"
    assert result["claim_evidence_matrix"][1]["quote_verified"] is True
    assert result["claim_evidence_matrix"][1]["verdict_eligible"] is True
    assert result["claim_coverage"]["qdrant_status"] == "success"
    assert result["claim_coverage"]["tavily_queries_attempted"] == 4
    assert result["claim_coverage"]["sources_with_raw_content"] == 1
    assert result["verification_trace"][0]["selected_source_title"] == "Paper X"
    assert result["verification_trace"][0]["source_selection_mode"] == "query_relevance_post_filter"
    assert "raw_content" not in result["verification_results"][0]


def test_claim_verification_uses_four_focused_basic_searches_and_raw_page_content():
    result, captured = _run(assessments=[_model_evidence()])

    assert len(captured["tavily_calls"]) == 4
    assert all(call["search_depth"] == "basic" for call in captured["tavily_calls"])
    assert all(call["max_results"] == 4 for call in captured["tavily_calls"])
    assert all(call["include_raw_content"] == "markdown" for call in captured["tavily_calls"])
    assert len({item["search_type"] for item in result["verification_trace"] if item["provider"] == "Tavily"}) == 4
    assert any("replication" in call["query"].lower() for call in captured["tavily_calls"])
    assert any("contradictory" in call["query"].lower() or "counterexample" in call["query"].lower() for call in captured["tavily_calls"])
    assert result["verification_trace"][0]["provider"] == "Qdrant"


def test_direct_support_and_contradiction_produce_partially_supported_verdict():
    sources = [
        {
            "title": "Independent replication",
            "url": "https://ieeexplore.ieee.org/document/123456",
            "content": "The independent replication reports a close match.",
            "raw_content": SUPPORT_PASSAGE,
            "published_date": "2026-08-12",
        },
        {
            "title": "Later counter-evaluation",
            "url": "https://link.springer.com/article/10.1007/example",
            "content": "The later evaluation reports a lower result.",
            "raw_content": CONTRADICTION_PASSAGE,
            "published_date": "2026-10-03",
        },
    ]
    result, _ = _run(
        search_results=sources,
        assessments=[
            _model_evidence("W1", relationship="reproduces", quote=SUPPORT_PASSAGE, subclaim_ids=["C1"]),
            _model_evidence("W2", relationship="contradicts", quote=CONTRADICTION_PASSAGE, subclaim_ids=["C1"]),
        ],
        subclaims=[
            {"subclaim_id": "C1", "verdict": "partially_supported", "evidence_ids": ["W1", "W2"], "summary": "The later evidence conflicts under the tested condition."},
        ],
    )

    assert result["claim_verdict_code"] == "partially_supported"
    assert result["claim_evidence_matrix"][1]["relationship"] == "reproduces"
    assert result["claim_evidence_matrix"][2]["relationship"] == "contradicts"
    assert result["claim_subclaim_outcomes"][0]["verdict"] == "partially_supported"
    assert result["claim_subclaim_outcomes"][0]["evidence_ids"] == ["W1", "W2"]


def test_non_verbatim_quote_cannot_change_verdict_or_display_unverified_model_summary():
    result, _ = _run(
        assessments=[
            _model_evidence(
                quote="This quotation sounds plausible but is not present in the source text.",
                relationship="supports",
            )
        ],
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["quote_verified"] is False
    assert web_row["verdict_eligible"] is False
    assert web_row["relationship"] == "unverified"
    assert web_row["evidence_excerpt"] is None
    assert "not accepted" in web_row["assessment"]
    assert result["claim_verdict_code"] == "inconclusive"
    assert all(item["verdict"] == "inconclusive" for item in result["claim_subclaim_outcomes"])


def test_search_snippet_without_extracted_source_text_is_never_direct_quote_evidence():
    result, _ = _run(
        raw_content=False,
        assessments=[_model_evidence()],
    )

    web_row = next(item for item in result["claim_evidence_matrix"] if item["evidence_id"] == "W1")
    assert web_row["quote_verified"] is False
    assert web_row["relationship"] == "unverified"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["sources_with_raw_content"] == 0


def test_invalid_evidence_ids_and_unknown_subclaim_ids_are_ignored():
    result, _ = _run(
        assessments=[
            _model_evidence("W999", relationship="supports"),
            _model_evidence("W1", relationship="supports", subclaim_ids=["C1", "C999"]),
        ],
        subclaims=[
            {"subclaim_id": "C1", "verdict": "supported", "evidence_ids": ["W1"], "summary": "C1 is supported."},
            {"subclaim_id": "C2", "verdict": "supported", "evidence_ids": ["W999"], "summary": "This unsupported summary must not appear."},
        ],
    )

    assert [item["evidence_id"] for item in result["claim_evidence_matrix"]] == ["S1", "W1"]
    web_row = result["claim_evidence_matrix"][1]
    assert web_row["subclaim_ids"] == ["C1"]
    assert result["claim_subclaim_outcomes"][0]["verdict"] == "supported"
    assert result["claim_subclaim_outcomes"][1]["verdict"] == "inconclusive"
    assert "unsupported summary" not in result["claim_subclaim_outcomes"][1]["summary"]
    assert result["claim_verdict_code"] == "partially_supported"


def test_no_search_results_never_confirms_original_claim():
    result, captured = _run(search_results=[], assessments=[])

    assert len(captured["tavily_calls"]) == 4
    assert result["claim_verdict_code"] == "inconclusive"
    assert "not confirmation" in result["claim_verdict_summary"]
    assert result["claim_coverage"]["unique_web_sources"] == 0
    assert result["claim_coverage"]["tavily_queries_succeeded"] == 4
    assert result["claim_evidence_matrix"][0]["relationship"] == "original_source"



def test_missing_active_qdrant_collection_is_skipped_without_creating_or_searching_it():
    result, captured = _run(
        qdrant_collection_exists=False,
        search_results=[],
        assessments=[],
    )

    assert captured["qdrant_calls"] == []
    assert result["claim_coverage"]["qdrant_status"] == "skipped_collection_missing"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["verification_trace"][0]["status"] == "skipped_collection_missing"


def test_qdrant_and_tavily_failures_are_traced_and_do_not_create_a_positive_verdict():
    result, captured = _run(
        qdrant_error=RuntimeError("Qdrant unavailable"),
        tavily_error=RuntimeError("Tavily unavailable"),
        qdrant_docs=[],
    )

    assert len(captured["qdrant_calls"]) == 2
    assert result["claim_coverage"]["qdrant_status"] == "failed"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["tavily_queries_attempted"] == 4
    assert result["claim_coverage"]["tavily_queries_succeeded"] == 0
    assert all(item["status"] == "failed" for item in result["verification_trace"] if item["provider"] == "Tavily")
    assert all(item["error_type"] == "RuntimeError" for item in result["verification_trace"] if item["provider"] in {"Qdrant", "Tavily"})


def test_failed_claim_extraction_does_not_treat_user_instruction_as_the_claim():
    class BrokenExtractor:
        def invoke(self, messages):
            raise RuntimeError("structured output failed")

    # A failing extractor must not turn the instruction into a proposition.
    result = run_claim_verification(
        {
            "original_query": "Check whether the paper's central finding is still valid.",
            "query": "rewritten unrelated search",
            "available_documents": [],
            "session_id": None,
            "messages": [],
        },
        claim_extraction_llm=BrokenExtractor(),
        assessment_llm=_FakeModel(_assessment_payload()),
        tavily_client_factory=lambda **kwargs: (_ for _ in ()).throw(AssertionError("Tavily must not run")),
        tavily_api_key="test-key",
        qdrant_search=lambda **kwargs: (_ for _ in ()).throw(AssertionError("Qdrant must not run")),
        qdrant_collection_exists=lambda active_session: False,
        dedupe_docs=rag_graph._dedupe_docs,
        document_manifest_builder=rag_graph._build_document_citation_manifest,
        group_docs_for_citations=rag_graph._group_docs_for_citations,
        external_manifest_builder=rag_graph._build_external_citation_manifest,
    )

    assert result["claim_scope"]["claim_found"] is False
    assert result["claim_scope"]["claim_text"] == ""
    assert result["claim_scope"]["extraction_status"] == "failed:RuntimeError"
    assert result["verification_queries"] == []
    assert result["claim_verdict_code"] == "inconclusive"


def test_original_paper_search_mirror_is_never_counted_as_independent_confirmation():
    original = {
        "title": "Paper X",
        "url": "https://arxiv.org/abs/2601.00001v2",
        "content": "The original paper states the result.",
        "raw_content": SUPPORT_PASSAGE,
        "published_date": "2026-01-04",
    }
    result, _ = _run(
        search_results=[original],
        assessments=[_model_evidence("W1", relationship="supports")],
    )

    # The original paper is already present in the uploaded Qdrant manifest.
    # Its Tavily mirror must be removed before it consumes the external-source budget.
    assert all(item["evidence_id"] != "W1" for item in result["claim_evidence_matrix"])
    assert result["claim_external_manifest"] == []
    assert result["claim_verdict_code"] == "inconclusive"


def test_subclaim_cannot_change_named_dataset_or_reverse_comparison_direction():
    scope = _scope_payload()
    scope["subclaims"] = [
        {"id": "C1", "text": "Model X version 2 achieved 92% accuracy on Dataset Z."},
        {"id": "C2", "text": "Model X version 2 scored below Baseline Z under protocol P."},
    ]
    result, _ = _run(scope=scope, search_results=[], assessments=[])
    assert result["claim_scope"]["subclaims"] == [{"id": "C1", "text": CLAIM}]


def test_named_scope_anchor_normalization_ignores_terminal_punctuation():
    assert _named_scope_anchors("Dataset Y.") == _named_scope_anchors("Dataset Y,")
    assert _named_scope_anchors("Protocol P.") == _named_scope_anchors("Protocol P")


def test_subclaim_decomposition_must_cover_numeric_and_named_parent_anchors():
    scope = _scope_payload()
    scope["subclaims"] = [
        {"id": "C1", "text": "Model X version 2 achieved 92% accuracy on Dataset Y."}
    ]

    result, _ = _run(scope=scope, search_results=[], assessments=[])

    # The subclaim omitted the baseline comparison and four-point margin.
    assert result["claim_scope"]["subclaims"] == [{"id": "C1", "text": CLAIM}]


def test_explicit_review_title_overrides_model_mislabelling_as_experimental():
    sources = [{
        "title": "A systematic review of Model X on Dataset Y",
        "url": "https://example.org/systematic-review-model-x",
        "content": "This systematic review synthesizes prior evaluations of Model X.",
        "raw_content": SUPPORT_PASSAGE,
        "published_date": "2026-08-12",
    }]
    result, _ = _run(
        search_results=sources,
        assessments=[_model_evidence(study_design="experimental")],
    )

    web_row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    )
    assert web_row["study_design"] == "survey_or_review"
    assert web_row["secondary_source_signal"] == "survey_or_review"
    assert web_row["verdict_eligible"] is False
    assert result["claim_verdict_code"] == "inconclusive"


def test_primary_experimental_title_is_not_mistaken_for_a_review():
    assert _detect_secondary_source(
        "Independent experimental evaluation of Model X",
        "We evaluate Model X on Dataset Y using a controlled benchmark.",
    ) is None


def test_university_news_release_is_secondary_even_when_model_labels_it_experimental():
    iit_url = "https://www.iit.edu/news/gpt-4-passes-bar-exam"
    iit_quote = (
        "GPT-4 scored a 75 percent on the bar exam, higher than the 68 percent "
        "average and good enough to place in the 90th percentile."
    )
    assert "secondary summary" in _publication_source_type(iit_url)
    assert _detect_secondary_source(
        "GPT-4 Passes the Bar Exam",
        "According to a new paper co-authored by Daniel Martin Katz. " + iit_quote,
        iit_url,
    ) == "secondary_summary"

    percentile_scope = _scope_payload()
    percentile_claim = (
        "GPT-4 achieved approximately the 90th percentile on the Uniform Bar Examination."
    )
    percentile_scope.update({
        "claim_text": percentile_claim,
        "metric": "percentile",
        "dataset": "Uniform Bar Examination",
        "model_or_method": "GPT-4",
        "subclaims": [{"id": "C1", "text": percentile_claim}],
    })
    result, _ = _run(
        scope=percentile_scope,
        user_query=(
            "Verify this claim from arXiv:2303.08774: " + percentile_claim
        ),
        search_results=[{
            "title": "GPT-4 Passes the Bar Exam",
            "url": iit_url,
            "content": "Illinois Tech news article reporting the Katz paper's findings.",
            "raw_content": iit_quote,
            "published_date": "2023-03-15",
        }],
        assessments=[_model_evidence(
            "W1",
            relationship="supports",
            quote=iit_quote,
            subclaim_ids=["C1"],
            study_design="experimental",
        )],
    )

    row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    )
    assert row["quote_verified"] is True
    assert row["study_design"] == "secondary_summary"
    assert row["secondary_source_signal"] == "secondary_summary"
    assert row["verdict_eligible"] is False
    assert "secondary material" in row["verdict_eligibility_reason"]
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["verdict_eligible_evidence_count"] == 0


def test_secondary_or_unknown_study_design_cannot_determine_the_verdict():
    for study_design in ("survey_or_review", "secondary_summary", "documentation", "other", "unknown"):
        result, _ = _run(
            assessments=[_model_evidence(study_design=study_design)],
        )
        web_row = next(
            item for item in result["claim_evidence_matrix"]
            if item["evidence_id"] == "W1"
        )
        assert web_row["quote_verified"] is True
        assert web_row["verdict_eligible"] is False
        assert "cannot determine the verdict" in web_row["verdict_eligibility_reason"]
        assert result["claim_verdict_code"] == "inconclusive"
        assert all(
            item["verdict"] == "inconclusive"
            for item in result["claim_subclaim_outcomes"]
        )


def test_indirect_evidence_is_retained_but_not_counted_in_the_verdict():
    result, _ = _run(
        assessments=[_model_evidence(directness="indirect")],
    )
    web_row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    )
    assert web_row["quote_verified"] is True
    assert web_row["verdict_eligible"] is False
    assert result["claim_verdict_code"] == "inconclusive"


def test_document_title_metadata_and_identifier_variants_can_ground_original_paper_identity():
    document = _document()
    document.page_content = ORIGINAL_PASSAGE
    document.metadata["title"] = "Paper X"
    payload = _scope_payload()
    payload["paper_identifiers"] = ["https://arxiv.org/abs/2601.00001v3"]
    validated = _validate_scope(
        payload,
        "Check the claim in the uploaded paper.",
        [{
            "evidence_id": "S1",
            "title": "Paper X",
            "source": "paper-x.pdf",
            "identifiers": ["arXiv:2601.00001"],
            "content": document.page_content,
        }],
    )
    assert validated["claim_found"] is True
    assert validated["paper_title"] == "Paper X"
    assert validated["paper_identifiers"] == ["https://arxiv.org/abs/2601.00001v3"]


def test_scope_fields_are_cleared_when_parent_claim_is_not_validated():
    payload = _scope_payload()
    payload["claim_text"] = "The paper is great."
    validated = _validate_scope(
        payload,
        "Check whether the paper is correct.",
        [],
    )
    assert validated["claim_found"] is False
    assert validated["claim_text"] == ""
    assert validated["paper_title"] is None
    assert validated["paper_identifiers"] == []
    assert validated["original_source_excerpt"] is None


def test_search_queries_preserve_scope_anchors_beyond_the_claim_prefix():
    scope = _scope_payload()
    scope["claim_text"] = (
        "This is a deliberately long proposition whose metric and dataset occur much later "
        "and would be dropped by a simple left-truncated query builder."
    )
    queries = _build_search_queries(scope, scope["claim_text"])
    joined = " ".join(query for _, query in queries)
    assert "Dataset Y" in joined
    assert "Model X" in joined
    assert "version 2" in joined
    assert "92% accuracy" in joined
    assert "Baseline Z" in joined


def test_source_identity_deduplicates_arxiv_and_doi_mirrors_without_using_cited_dois():
    arxiv = _normalise_search_batches([
        ("one", [{
            "title": "Paper",
            "url": "https://arxiv.org/abs/2601.00001v1",
            "raw_content": "Original full paper text.",
        }]),
        ("two", [{
            "title": "Paper",
            "url": "https://ar5iv.labs.arxiv.org/html/2601.00001",
            "raw_content": "Original full paper text.",
        }]),
    ])
    doi = _normalise_search_batches([
        ("one", [{
            "title": "Paper",
            "url": "https://doi.org/10.5555/example.paper",
            "raw_content": "Full text.",
        }]),
        ("two", [{
            "title": "Paper",
            "url": "https://publisher.example/doi/10.5555/example.paper",
            "raw_content": "Full text.",
        }]),
    ])
    cited_doi = _source_identity(
        "https://publisher.example/articles/another-paper",
        "Another paper",
        "This paper cites DOI: 10.5555/example.paper in its references.",
    )

    assert len(arxiv) == 1
    assert arxiv[0]["source_identity"] == "arxiv:2601.00001"
    assert arxiv[0]["search_types"] == ["one", "two"]
    assert len(doi) == 1
    assert doi[0]["source_identity"] == "doi:10.5555/example.paper"
    assert cited_doi.startswith("url:https://publisher.example/articles/another-paper")


def test_verifiable_evidence_quote_requires_eight_to_thirty_five_exact_words():
    source = "An independent evaluation on Dataset Y found that Model X version 2 achieved 92% accuracy under protocol P."
    assert _is_verifiable_evidence_excerpt(source, "An independent evaluation on Dataset Y found that Model X version 2 achieved")
    assert not _is_verifiable_evidence_excerpt(source, "An independent evaluation on Dataset Y")
    assert not _is_verifiable_evidence_excerpt(source, "The quotation does not occur in the source and is not exact at all.")


def test_original_paper_identifier_normalization_matches_doi_and_arxiv_variants():
    assert _canonical_identifier("DOI: 10.5555/EXAMPLE.PAPER.") == "doi:10.5555/example.paper"
    assert _canonical_identifier("https://doi.org/10.5555/example.paper") == "doi:10.5555/example.paper"
    assert _canonical_identifier("arXiv:2601.00001v3") == "arxiv:2601.00001"
    assert _canonical_identifier("2601.00001") == "arxiv:2601.00001"

def test_search_source_budget_round_robins_all_four_search_categories():
    batches = []
    for category in ("original", "reproduction", "contradiction", "subsequent"):
        batches.append((category, [
            {
                "title": f"{category} paper {index}",
                "url": f"https://example.com/{category}/{index}",
                "content": f"Evidence record for {category} paper {index}.",
                "raw_content": f"Full source text for {category} paper {index}.",
            }
            for index in range(4)
        ]))

    results = _normalise_search_batches(batches)

    assert len(results) == 10
    categories = {
        category
        for result in results
        for category in result["search_types"]
    }
    assert categories == {"original", "reproduction", "contradiction", "subsequent"}
    counts = {
        category: sum(category in result["search_types"] for result in results)
        for category in categories
    }
    assert all(count >= 2 for count in counts.values())


def test_subclaim_ids_are_reassigned_after_parent_grounding_and_duplicates_are_removed():
    scope = _scope_payload()
    scope["subclaims"] = [
        {"id": "C2", "text": "Model X version 2 achieved 92% accuracy on Dataset Y."},
        {"id": "C2", "text": "Model X version 2 exceeded Baseline Z by four percentage points under protocol P."},
        {"id": "C9", "text": "Model X version 2 achieved 92% accuracy on Dataset Y."},
    ]

    result, _ = _run(scope=scope, search_results=[], assessments=[])

    subclaims = result["claim_scope"]["subclaims"]
    assert [item["id"] for item in subclaims] == ["C1", "C2"]
    assert [item["text"] for item in subclaims] == [
        "Model X version 2 achieved 92% accuracy on Dataset Y.",
        "Model X version 2 exceeded Baseline Z by four percentage points under protocol P.",
    ]


def test_ungrounded_or_scope_changing_subclaim_decomposition_falls_back_to_parent_claim():
    scope = _scope_payload()
    scope["subclaims"] = [
        {"id": "C1", "text": "First distinct testable proposition."},
        {"id": "C2", "text": "Model X version 2 achieved 99% accuracy on Dataset Y."},
    ]

    result, _ = _run(scope=scope, search_results=[], assessments=[])

    assert result["claim_scope"]["subclaims"] == [{"id": "C1", "text": CLAIM}]


def test_secondary_document_with_original_quote_is_not_confirmed_as_original_paper():
    review = Document(
        page_content=(
            "Review Paper Y discusses results reported by Paper X.\\n\\n"
            + ORIGINAL_PASSAGE
        ),
        metadata={
            "title": "Review Paper Y",
            "source": "review-paper-y.pdf",
            "page_number": 12,
            "section_title": "Discussion of prior work",
            "element_type": "Text",
            "chunk_index": 21,
        },
    )

    result, _ = _run(
        qdrant_docs=[review],
        search_results=[],
        assessments=[],
    )

    scope = result["claim_scope"]
    assert scope["original_source_candidate_ids"] == ["S1"]
    assert scope["original_source_evidence_ids"] == []
    assert scope["original_source_candidate_found"] is True
    assert scope["original_source_found"] is False

    row = result["claim_evidence_matrix"][0]
    assert row["relationship"] == "original_source_candidate"
    assert row["quote_verified"] is True
    assert row["directness"] == "unknown"
    assert result["claim_verdict_code"] == "inconclusive"


def test_original_paper_title_wrappers_are_normalized_without_fuzzy_matching():
    assert _normalise_paper_title(
        "[PDF] [2601.00001v2] Paper X | arXiv"
    ) == _normalise_paper_title("Paper X.pdf")
    assert _normalise_paper_title(
        "Paper X | Semantic Scholar"
    ) == _normalise_paper_title("Paper X")
    assert _normalise_paper_title("Paper X Extended") != _normalise_paper_title("Paper X")

def test_generic_claim_validity_instruction_is_not_accepted_as_a_testable_claim():
    scope = _scope_payload()
    scope["claim_text"] = "The paper's central finding is still valid."
    scope["paper_title"] = None
    scope["paper_identifiers"] = []
    scope["original_source_excerpt"] = None

    result, captured = _run(
        scope=scope,
        available_documents=[],
        qdrant_docs=[],
        search_results=[],
        assessments=[],
        user_query="Check whether the paper's central finding is still valid.",
    )

    assert result["claim_scope"]["claim_found"] is False
    assert result["claim_scope"]["claim_text"] == ""
    assert result["verification_queries"] == []
    assert captured["tavily_calls"] == []
    assert result["claim_verdict_code"] == "inconclusive"

def test_subclaim_summary_uses_deterministic_wording_not_model_generated_prose():
    model_summary = "This conclusively proves the claim beyond any doubt."
    result, _ = _run(
        assessments=[_model_evidence()],
        subclaims=[{
            "subclaim_id": "C1",
            "verdict": "supported",
            "evidence_ids": ["W1"],
            "summary": model_summary,
        }],
    )

    outcome = result["claim_subclaim_outcomes"][0]
    assert outcome["verdict"] == "supported"
    assert outcome["evidence_ids"] == ["W1"]
    assert outcome["summary"] == (
        "Direct quote-verified supporting primary-study evidence was found for this subclaim."
    )
    assert model_summary not in outcome["summary"]

def test_extracted_claim_must_match_the_quoted_original_passage_scope():
    document_text = _document().page_content
    payload = _scope_payload()
    payload["claim_text"] = (
        "On Dataset Y, Model X version 2 achieved 99% accuracy under protocol P."
    )
    result = _validate_scope(
        payload,
        "Check whether Paper X's reported claim remains correct.",
        [{
            "evidence_id": "S1",
            "content": document_text,
        }],
    )
    assert result["original_source_found"] is False
    assert result["claim_found"] is False
    assert result["claim_text"] == ""

    # A changed named dataset is also a scope change, even when most other
    # claim words and all numerical values remain the same.
    payload["claim_text"] = (
        "On Dataset Z, Model X version 2 achieved 92% accuracy under protocol P, "
        "exceeding Baseline Z by four percentage points."
    )
    changed_dataset = _validate_scope(
        payload,
        "Check whether Paper X's reported claim remains correct.",
        [{
            "evidence_id": "S1",
            "content": document_text,
        }],
    )
    assert changed_dataset["claim_found"] is False
    assert changed_dataset["claim_text"] == ""


def test_assessment_context_interleaves_original_documents_and_later_web_evidence():
    documents = [
        {
            "evidence_id": f"S{index}",
            "source_kind": "active_session_document",
            "title": f"Uploaded paper {index}",
            "content": f"DOCUMENT_{index} " + ("document evidence " * 600),
            "quote_verification_available": True,
        }
        for index in range(1, 9)
    ]
    web = [
        {
            "evidence_id": f"W{index}",
            "source_kind": "live_web",
            "title": f"Later research {index}",
            "content": f"WEB_{index} " + ("later study evidence " * 600),
            "quote_verification_available": True,
        }
        for index in range(1, 7)
    ]

    prompt = _assessment_prompt(_scope_payload(), documents + web)

    assert "'evidence_id': 'S1'" in prompt
    assert "'evidence_id': 'W1'" in prompt
    assert "'evidence_id': 'S4'" in prompt
    assert "'evidence_id': 'W4'" in prompt

def test_publication_type_uses_real_host_boundaries_not_domain_substrings():
    assert _publication_source_type("https://dl.acm.org/doi/10.1145/example") == (
        "publisher or venue-hosted record; acceptance status must be checked"
    )
    assert _publication_source_type("https://evilacm.org.attacker.example/paper") == (
        "web search record; publication type not established"
    )
    assert _publication_source_type("https://arxiv.org/abs/2601.00001") == (
        "arXiv/preprint copy; peer-review status not established"
    )
    assert _publication_source_type("https://arxiv.org.attacker.example/abs/2601.00001") == (
        "web search record; publication type not established"
    )


def test_duplicate_source_evidence_count_is_not_limited_by_snippet_preview_cap():
    batches = [
        (f"query_{index}", [{
            "title": "Same work",
            "url": "https://example.com/paper",
            "content": f"Search snippet from query {index}.",
            "raw_content": f"Full paper text version {index}.",
        }])
        for index in range(5)
    ]

    results = _normalise_search_batches(batches)

    assert len(results) == 1
    assert results[0]["evidence_count"] == 5
    assert len(results[0]["snippet_samples"]) == 3
    assert results[0]["search_types"] == [f"query_{i}" for i in range(5)]




def test_one_source_can_assess_different_subclaims_with_different_relationships():
    support_quote = (
        "On Dataset Y, Model X version 2 achieved 92% accuracy under protocol P."
    )
    contradiction_quote = (
        "In a separate comparison, Model X version 2 exceeded Baseline Z by one percentage point under protocol P."
    )
    source_text = support_quote + "\n\n" + contradiction_quote
    result, _ = _run(
        search_results=[{
            "title": "Independent mixed evaluation",
            "url": "https://example.org/independent-mixed-evaluation",
            "content": "The study reports separate metric and baseline comparisons.",
            "raw_content": source_text,
            "published_date": "2026-11-04",
        }],
        assessments=[
            _model_evidence(
                "W1",
                relationship="supports",
                quote=support_quote,
                subclaim_ids=["C1"],
            ),
            _model_evidence(
                "W1",
                relationship="contradicts",
                quote=contradiction_quote,
                subclaim_ids=["C2"],
            ),
        ],
    )

    source_rows = [
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    ]
    by_subclaim = {
        item["subclaim_ids"][0]: item for item in source_rows
    }
    outcomes = {
        item["subclaim_id"]: item["verdict"]
        for item in result["claim_subclaim_outcomes"]
    }

    assert len(source_rows) == 2
    assert by_subclaim["C1"]["relationship"] == "supports"
    assert by_subclaim["C2"]["relationship"] == "contradicts"
    assert by_subclaim["C1"]["verdict_eligible"] is True
    assert by_subclaim["C2"]["verdict_eligible"] is True
    assert outcomes == {"C1": "supported", "C2": "contradicted"}
    assert result["claim_verdict_code"] == "partially_supported"
    # Two source/subclaim rows refer to one unique paper, not two independent sources.
    assert result["claim_coverage"]["verdict_eligible_evidence_count"] == 1
    assert result["claim_coverage"]["verdict_eligible_source_subclaim_assessment_count"] == 2
    assert result["claim_coverage"]["ambiguous_source_subclaim_assessment_count"] == 0


def test_conflicting_assessments_for_same_source_and_subclaim_are_excluded():
    support_quote = (
        "On Dataset Y, Model X version 2 achieved 92% accuracy under protocol P."
    )
    contradiction_quote = (
        "In a separate comparison, Model X version 2 exceeded Baseline Z by one percentage point under protocol P."
    )
    result, _ = _run(
        scope={
            **_scope_payload(),
            "subclaims": [
                {"id": "C1", "text": CLAIM},
            ],
        },
        search_results=[{
            "title": "Independent mixed evaluation",
            "url": "https://example.org/conflicting-evaluation",
            "content": "The study reports two comparisons.",
            "raw_content": support_quote + "\n\n" + contradiction_quote,
            "published_date": "2026-11-04",
        }],
        assessments=[
            _model_evidence(
                "W1",
                relationship="supports",
                quote=support_quote,
                subclaim_ids=["C1"],
            ),
            _model_evidence(
                "W1",
                relationship="contradicts",
                quote=contradiction_quote,
                subclaim_ids=["C1"],
            ),
        ],
    )

    row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    )
    assert row["relationship"] == "ambiguous"
    assert row["quote_verified"] is True
    assert row["verdict_eligible"] is False
    assert "Conflicting model-assessed relationships" in row["assessment"]
    assert result["claim_subclaim_outcomes"][0]["verdict"] == "inconclusive"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["verdict_eligible_evidence_count"] == 0
    assert result["claim_coverage"]["ambiguous_source_subclaim_assessment_count"] == 1


def test_identical_duplicate_source_subclaim_assessments_are_deduplicated():
    scope = {
        **_scope_payload(),
        "subclaims": [
            {"id": "C1", "text": "Model X version 2 achieved 92% accuracy on Dataset Y."},
        ],
    }
    result, _ = _run(
        scope=scope,
        assessments=[
            _model_evidence("W1", relationship="supports", quote=SUPPORT_PASSAGE, subclaim_ids=["C1"]),
            _model_evidence("W1", relationship="supports", quote=SUPPORT_PASSAGE, subclaim_ids=["C1"]),
        ],
    )

    source_rows = [
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1"
    ]
    assert len(source_rows) == 1
    assert source_rows[0]["verdict_eligible"] is True
    assert result["claim_verdict_code"] == "supported"
    assert result["claim_coverage"]["verdict_eligible_evidence_count"] == 1
    assert result["claim_coverage"]["ambiguous_source_subclaim_assessment_count"] == 0



def test_explicit_arxiv_identifier_scopes_both_qdrant_passes_to_matching_uploaded_paper():
    target_title = "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs"
    result, captured = _run(
        available_documents=[
            target_title,
            "[2303.08774] GPT-4 Technical Report",
            "Meridian Arcworks Employee Policy Manual",
        ],
        user_query=(
            "Verify the main claims of arXiv:1910.06708. "
            "Has subsequent research reproduced, challenged or superseded its findings?"
        ),
    )

    assert captured["qdrant_calls"][0]["source_title"] == target_title
    assert captured["qdrant_calls"][1]["source_title"] == target_title
    assert "1910.06708" in captured["qdrant_calls"][0]["query"]
    assert result["verification_trace"][0]["source_selection_mode"] == "explicit_exact_title_post_filter"


def test_requested_source_title_resolves_only_a_unique_explicit_arxiv_match():
    docs = [
        "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs",
        "[2303.08774] GPT-4 Technical Report",
        "Meridian Arcworks Employee Policy Manual",
    ]

    assert _requested_source_title(
        "Verify arXiv:1910.06708", docs
    ) == docs[0]
    assert _requested_source_title(
        "Verify the main claims of the uploaded papers", docs
    ) is None


def test_scope_prompt_treats_interrogative_paper_verification_as_claim_discovery():
    question = (
        "Are DKGE's link-prediction results independently reproduced? "
        "Have later studies reported contradictory findings?"
    )
    prompt = _scope_prompt(
        question,
        ["[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs"],
        [{
            "evidence_id": "S1",
            "title": "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs",
            "page": 7,
            "section": "Experiments",
            "content": ORIGINAL_PASSAGE,
        }],
    )

    assert "question rather than an assertion" in prompt
    assert "independently reproduced" in prompt
    assert "most central, testable empirical finding" in prompt
    assert "matching uploaded paper" in prompt


def test_search_queries_prioritise_method_metric_dataset_and_original_identifier():
    scope = {
        **_scope_payload(),
        "paper_title": "Efficiently Embedding Dynamic Knowledge Graphs",
        "paper_identifiers": ["arXiv:1910.06708"],
        "model_or_method": "DKGE",
        "metric": "online update efficiency",
        "dataset": "dynamic knowledge graphs",
        "baseline_or_comparator": "static and dynamic KG embedding models",
        "claim_text": (
            "DKGE has comparable effectiveness and much better efficiency in online learning "
            "compared with state-of-the-art static and dynamic KG embedding models on dynamic datasets."
        ),
    }
    queries = dict(_build_search_queries(
        scope,
        "Are DKGE's link-prediction results independently reproduced? "
        "Have later studies reported contradictory findings?",
    ))

    assert "1910.06708" in queries["original_paper_and_exact_claim"]
    independent_query = queries["independent_reproduction"].casefold()
    assert "dkge" in independent_query
    assert "online update efficiency" in independent_query
    assert "dynamic knowledge graphs" in independent_query
    assert "link-prediction" in independent_query
    contradictory_query = queries["contradictory_or_qualifying_evidence"].casefold()
    assert "counterexample" in contradictory_query
    assert "contradictory" in contradictory_query


def test_original_paper_mirrors_are_excluded_before_the_external_source_cap():
    scope = {
        "paper_title": "Paper X",
        "paper_identifiers": ["arXiv:2601.00001"],
    }
    mirrors = [
        {
            "title": "Paper X",
            "url": f"https://mirror-{index}.example/paper-x",
            "content": "An indexed copy of the original work.",
            "raw_content": "Original source passage.",
        }
        for index in range(12)
    ]
    independent = {
        "title": "Independent later evaluation",
        "url": "https://journal.example/independent-evaluation",
        "content": "A later independent evaluation.",
        "raw_content": "An independent study evaluated the method on another dataset.",
    }
    results = _normalise_search_batches(
        [("subsequent_work", mirrors + [independent])],
        scope=scope,
    )

    assert len(results) == 1
    assert results[0]["title"] == "Independent later evaluation"



def test_claim_extraction_failure_uses_only_a_verbatim_result_sentence_from_the_selected_source():
    result, captured = _run(
        scope=RuntimeError("simulated structured-output provider failure"),
        available_documents=["Paper X"],
        user_query="Verify the main claims of Paper X.",
    )

    assert result["claim_scope"]["claim_found"] is True
    assert result["claim_scope"]["extraction_status"].startswith(
        "fallback_source_sentence_after_failed:RuntimeError"
    )
    assert result["claim_scope"]["original_source_excerpt"] == result["claim_scope"]["claim_text"]
    assert result["claim_scope"]["original_source_found"] is True
    assert len(captured["tavily_calls"]) == 4
    assert any(item["provider"] == "local_source_fallback" for item in result["verification_trace"])
    assert result["claim_coverage"]["claim_extraction_status"].startswith(
        "fallback_source_sentence_after_failed:RuntimeError"
    )


def test_source_title_inference_uses_query_topic_and_rejects_ambiguous_multi_document_matches():
    from langchain_core.documents import Document

    dkge_title = "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs"
    gpt_title = "[2303.08774] GPT-4 Technical Report"
    manual_title = "Meridian Arcworks Employee Policy Manual"
    docs = [
        Document(
            page_content="DKGE evaluates link prediction on dynamic knowledge graphs and reports online update efficiency.",
            metadata={"title": dkge_title},
        ),
        Document(
            page_content="GPT-4 is evaluated on academic and professional benchmarks.",
            metadata={"title": gpt_title},
        ),
        Document(
            page_content="The policy manual defines employee leave and workplace benefits.",
            metadata={"title": manual_title},
        ),
    ]

    selected = _infer_target_document_title(
        "Are DKGE's link-prediction results independently reproduced?",
        docs,
        [dkge_title, gpt_title, manual_title],
    )
    assert selected == dkge_title

    ambiguous = _infer_target_document_title(
        "Are the paper's results independently reproduced?",
        docs,
        [dkge_title, gpt_title, manual_title],
    )
    assert ambiguous is None

    # A single returned result must not be selected just because it is the
    # only candidate in the top-k set when several papers are uploaded.
    irrelevant_only = _infer_target_document_title(
        "Are DKGE's link-prediction results independently reproduced?",
        [docs[1]],
        [dkge_title, gpt_title, manual_title],
    )
    assert irrelevant_only is None


def test_fallback_requires_a_result_sentence_relevant_to_the_verification_question():
    source = {
        "title": "Paper X",
        "section": "4. Experimental results",
        "identifiers": ["arXiv:2601.00001"],
        "url": "https://arxiv.org/abs/2601.00001",
        "content": ORIGINAL_PASSAGE,
    }

    fallback = _fallback_claim_scope_from_documents(
        "Verify the main claims of arXiv:2601.00001.",
        [source],
    )
    assert fallback is not None
    assert fallback["claim_text"] == ORIGINAL_PASSAGE
    assert fallback["original_source_excerpt"] == ORIGINAL_PASSAGE

    broad_interrogative = _fallback_claim_scope_from_documents(
        "What do subsequent independent studies confirm or challenge?",
        [source],
    )
    assert broad_interrogative is not None
    assert broad_interrogative["claim_text"] == ORIGINAL_PASSAGE

    unrelated = _fallback_claim_scope_from_documents(
        "Did the paper's clinical mortality result replicate?",
        [source],
    )
    assert unrelated is None


def test_original_paper_matching_handles_publisher_and_repository_title_suffixes():
    scope = {
        "paper_title": "Efficiently Embedding Dynamic Knowledge Graphs",
        "paper_identifiers": ["arXiv:1910.06708"],
    }
    source = {
        "title": "Efficiently Embedding Dynamic Knowledge Graphs - Aalborg University's Research Portal",
        "source_identity": "url:https://vbn.aau.dk/en/publications/efficiently-embedding-dynamic-knowledge-graphs",
    }

    assert _matches_original_paper(source, scope) is True



def test_publisher_and_university_mirrors_are_removed_before_external_source_budget():
    scope = {
        "paper_title": "Efficiently Embedding Dynamic Knowledge Graphs",
        "paper_identifiers": ["arXiv:1910.06708"],
    }
    mirror_results = [
        {
            "title": "Efficiently Embedding Dynamic Knowledge Graphs - Aalborg University's Research Portal",
            "url": "https://vbn.aau.dk/en/publications/efficiently-embedding-dynamic-knowledge-graphs",
            "content": "Repository record for the original paper.",
            "raw_content": "Original paper abstract and metadata.",
        },
        {
            "title": "Efficiently Embedding Dynamic Knowledge Graphs - ScienceDirect",
            "url": "https://www.sciencedirect.com/science/article/abs/pii/S0950705122005548",
            "content": "Publisher record for the original paper.",
            "raw_content": "Original paper abstract and metadata.",
        },
    ]

    results = _normalise_search_batches(
        [("subsequent_work", mirror_results)],
        scope=scope,
    )

    assert results == []



def test_explicitly_named_independent_studies_are_preserved_in_targeted_search_queries():
    query = (
        'Verify the GPT-4 bar-exam claim. Compare the findings of independent studies, '
        'particularly Katz et al., "GPT-4 passes the bar exam", and Martínez, '
        '"Re-evaluating GPT-4\'s bar exam performance".'
    )
    targets = _extract_requested_study_targets(query)

    assert targets == [
        "Katz et al.: GPT-4 passes the bar exam",
        "Martínez: Re-evaluating GPT-4's bar exam performance",
    ]

    scope = {
        **_scope_payload(),
        "paper_title": "GPT-4 Technical Report",
        "paper_identifiers": ["arXiv:2303.08774"],
        "model_or_method": "GPT-4",
        "metric": "Uniform Bar Examination percentile",
        "claim_text": (
            "GPT-4 achieved approximately the 90th percentile on the Uniform Bar Examination."
        ),
    }
    queries = dict(_build_search_queries(scope, query))

    assert _study_target_query_phrase(targets[0]) == '"GPT-4 passes the bar exam" "Katz et al."'
    assert _study_target_query_phrase(targets[1]) == '"Re-evaluating GPT-4\'s bar exam performance" "Martínez"'
    assert '"GPT-4 passes the bar exam"' in queries["independent_reproduction"]
    assert '"Katz et al."' in queries["independent_reproduction"]
    assert '"Re-evaluating GPT-4\'s bar exam performance"' in queries["contradictory_or_qualifying_evidence"]
    assert '"Martínez"' in queries["contradictory_or_qualifying_evidence"]
    assert "author manuscript" in queries["independent_reproduction"]
    assert "full text" in queries["contradictory_or_qualifying_evidence"]
    assert all(_study_target_query_phrase(target) in queries["subsequent_work"] for target in targets)


def test_cross_repository_copies_of_the_same_named_study_are_one_external_source():
    title = "Re-evaluating GPT-4's bar exam performance"
    passage = "The study recalculates the reported percentile using a different test-taker population."
    batches = [("independent_reproduction", [
        {
            "title": title,
            "url": "https://dspace.mit.edu/entities/publication/example",
            "content": "The independent study reassesses the percentile estimate.",
            "raw_content": passage,
            "published_date": "2024-03-30",
        },
        {
            "title": title + " - Institute for Law & AI",
            "url": "https://law-ai.org/re-evaluating-gpt-4s-bar-exam-performance",
            "content": "The same study discusses test-taker populations and grading.",
            "raw_content": passage,
        },
        {
            "title": "Re-Evaluating GPT-4's Bar Exam Performance by Eric Martínez :: SSRN",
            "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4441311",
            "content": "SSRN record for the same study.",
            "raw_content": passage,
        },
        {
            "title": "Re-evaluating GPT-4's bar exam performance by Eric H. Martínez",
            "url": "https://scholarship.law.tamu.edu/facscholar/2405",
            "content": "University repository record for the same study.",
            "raw_content": passage,
        },
        {
            "title": title,
            "url": "https://doi.org/10.2139/ssrn.4441311",
            "content": "DOI record for the same study.",
            "raw_content": passage,
        },
    ])]

    results = _normalise_search_batches(batches)

    assert len(results) == 1
    assert results[0]["evidence_count"] == 5
    assert len(results[0]["source_urls"]) == 5
    assert results[0]["source_identity"].startswith("title:")
    assert _normalise_search_result_title(
        "https://scholarship.law.tamu.edu/facscholar/2405",
        "Re-evaluating GPT-4's bar exam performance by Eric H. Martínez",
    ) == _normalise_paper_title("Re-evaluating GPT-4's bar exam performance")


def test_uploaded_claim_evidence_groups_all_chunks_from_one_paper_into_one_source_record():
    title = "[2303.08774] GPT-4 Technical Report"
    url = "https://arxiv.org/abs/2303.08774"
    docs = [
        Document(
            page_content=f"Unique passage from page {page}.",
            metadata={
                "title": title,
                "source": "gpt-4-report.pdf",
                "url": url,
                "page_number": page,
                "section_title": section,
                "element_type": "Text",
                "chunk_index": index,
                "arxiv_id": "2303.08774",
            },
        )
        for index, (page, section) in enumerate([
            (6, "Benchmarks"),
            (5, "Uniform Bar Examination"),
            (30, "Technical appendix"),
        ])
    ]

    def manifest_builder(items):
        return [
            {
                "citation_id": f"S{index}",
                "title": title,
                "source": "gpt-4-report.pdf",
                "url": url,
                "page": (doc.metadata or {}).get("page_number"),
                "section": (doc.metadata or {}).get("section_title"),
                "element_type": "Text",
                "evidence_count": 1,
            }
            for index, doc in enumerate(items, start=1)
        ]

    def groups_builder(items):
        return [{"doc_indices": [index]} for index in range(len(items))]

    manifest, evidence = _build_document_evidence(
        docs,
        manifest_builder,
        groups_builder,
    )

    assert len(manifest) == 1
    assert len(evidence) == 1
    assert manifest[0]["citation_id"] == "S1"
    assert manifest[0]["source_pages"] == [6, 5, 30]
    assert manifest[0]["source_citation_ids"] == ["S1", "S2", "S3"]
    assert evidence[0]["evidence_id"] == "S1"
    assert evidence[0]["citation_ids"] == ["S1", "S2", "S3"]
    assert evidence[0]["source_identity"] == "arxiv:2303.08774"
    assert all(f"Unique passage from page {page}." in evidence[0]["content"] for page in (6, 5, 30))



def test_named_study_targets_are_preserved_in_scope_assessment_and_coverage():
    query = (
        'Compare the studies, particularly Katz et al., "GPT-4 passes the bar exam", '
        'and Martínez, "Re-evaluating GPT-4\'s bar exam performance".'
    )
    expected = [
        "Katz et al.: GPT-4 passes the bar exam",
        "Martínez: Re-evaluating GPT-4's bar exam performance",
    ]
    result, captured = _run(user_query=query)

    assert result["claim_scope"]["requested_study_targets"] == expected
    assert result["claim_coverage"]["requested_study_targets"] == expected
    assessment_prompt = captured["assessment_model"].messages[0][0]["content"]
    assert "inspect each named study as a separate work" in assessment_prompt.casefold()
    assert all(target in assessment_prompt for target in expected)



def test_conflicting_explicit_paper_identifiers_prevent_title_only_deduplication():
    title = "A Long and Distinctive Study Title About Model Evaluation"
    batches = [("subsequent_work", [
        {
            "title": title,
            "url": "https://doi.org/10.1000/study-one",
            "raw_content": "Full text for paper one.",
            "content": "First primary study.",
        },
        {
            "title": title,
            "url": "https://doi.org/10.1000/study-two",
            "raw_content": "Full text for paper two.",
            "content": "Second primary study.",
        },
    ])]

    results = _normalise_search_batches(batches)

    assert len(results) == 2
    assert {item["source_identity"] for item in results} == {
        "doi:10.1000/study-one",
        "doi:10.1000/study-two",
    }


def test_exact_named_study_hits_are_prioritized_before_the_external_source_cap():
    scope = {
        "requested_study_targets": [
            "Katz et al.: GPT-4 passes the bar exam",
            "Martínez: Re-evaluating GPT-4's bar exam performance",
        ],
    }
    batches = []
    for batch_index in range(4):
        results = [
            {
                "title": f"Unrelated general result {batch_index}-{rank} about research",
                "url": f"https://example{batch_index}.org/result-{rank}",
                "content": "General related commentary.",
                "raw_content": "Some unrelated text.",
                "score": 0.99,
            }
            for rank in range(4)
        ]
        batches.append((f"search_{batch_index}", results))

    batches[2][1][0] = {
        "title": "GPT-4 passes the bar exam by Daniel Martin Katz",
        "url": "https://law.repository.example.edu/papers/gpt4-bar-exam",
        "content": "University-hosted record of the named research paper.",
        "raw_content": "Daniel Martin Katz and colleagues present the primary study, its experiment and the reported Uniform Bar Examination score.",
        "score": 0.4,
    }
    batches[3][1][3] = {
        "title": "GPT-4 Passes the Bar Exam - Daniel Martin Katz et al. - Google Books",
        "url": "https://books.google.com/books?id=example",
        "content": "Bibliographic listing for the named study.",
        "raw_content": "",
        "score": 0.1,
    }

    results = _normalise_search_batches(batches, scope=scope)

    assert len(results) == 10
    assert any("GPT-4 Passes the Bar Exam" in item["title"] for item in results)
    assert results[0]["url"] == "https://law.repository.example.edu/papers/gpt4-bar-exam"
    assert bool(results[0]["raw_content"]) is True


def test_named_study_coverage_distinguishes_catalogue_only_from_assessed_full_text():
    targets = [
        "Katz et al.: GPT-4 passes the bar exam",
        "Martínez: Re-evaluating GPT-4's bar exam performance",
    ]
    results = [
        {
            "title": "GPT-4 Passes the Bar Exam - Daniel Martin Katz et al. - Google Books",
            "url": "https://books.google.com/books?id=example",
            "source_urls": ["https://books.google.com/books?id=example"],
            "source_identity": "title:gpt 4 passes the bar exam daniel martin katz et al",
            "raw_content": "",
        },
        {
            "title": "Re-evaluating GPT-4's bar exam performance",
            "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4441311",
            "source_urls": ["https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4441311"],
            "source_identity": "title:re evaluating gpt 4 s bar exam performance",
            "raw_content": "Full text of the named study.",
        },
    ]
    manifest = [
        {"citation_id": "W1", "source_identity": results[0]["source_identity"]},
        {"citation_id": "W2", "source_identity": results[1]["source_identity"]},
    ]
    matrix = [
        {
            "evidence_id": "W1",
            "quote_verified": False,
            "verdict_eligible": False,
        },
        {
            "evidence_id": "W2",
            "quote_verified": True,
            "verdict_eligible": True,
        },
    ]

    coverage = _build_requested_study_coverage(targets, results, manifest, matrix)

    assert coverage[0]["status"] == "search_record_only_no_page_text"
    assert coverage[0]["verdict_eligible"] is False
    assert coverage[1]["status"] == "assessed_and_verdict_eligible"
    assert coverage[1]["quote_verified"] is True



def test_original_paper_mirror_with_institutional_author_byline_is_not_later_evidence():
    scope = {
        "paper_title": "GPT-4 Technical Report",
        "paper_identifiers": ["arXiv:2303.08774"],
    }
    source = {
        "title": "GPT-4 Technical Report by OpenAI Research Team",
        "url": "https://repository.example.edu/research/gpt-4-technical-report",
        "source_identity": "url:https://repository.example.edu/research/gpt-4-technical-report",
    }

    assert _matches_original_paper(source, scope) is True



def test_merged_study_prefers_a_url_that_supplied_quote_verifiable_page_text():
    title = "A Long Distinctive Study Title About Independent Model Evaluation"
    results = _normalise_search_batches([
        ("independent_reproduction", [
            {
                "title": title,
                "url": "https://books.google.com/books?id=catalogue-only",
                "content": "Bibliographic listing only.",
                "raw_content": "",
            },
            {
                "title": title,
                "url": "https://repository.example.edu/full-text/study",
                "content": "Institutional repository copy.",
                "raw_content": "Full extracted research passage with the study results and methodology.",
            },
        ]),
    ])

    assert len(results) == 1
    assert results[0]["url"] == "https://repository.example.edu/full-text/study"
    assert results[0]["source_urls"] == [
        "https://books.google.com/books?id=catalogue-only",
        "https://repository.example.edu/full-text/study",
    ]
    assert results[0]["source_content_urls"] == [
        "https://repository.example.edu/full-text/study"
    ]



def test_metric_alignment_rejects_scaled_score_as_percentile_evidence():
    subclaim = (
        "GPT-4 achieved approximately the 90th percentile on the Uniform Bar Examination."
    )
    scaled_score_quote = (
        "GPT-4 scores approximately 297 points, significantly in excess of the passing "
        "threshold for all UBE jurisdictions."
    )
    percentile_quote = (
        "GPT-4 achieved approximately the 90th percentile on the Uniform Bar Examination."
    )
    top_decile_quote = (
        "GPT-4 ranked in the top 10% of examinees on the Uniform Bar Examination."
    )
    different_percentile_quote = (
        "GPT-4 achieved approximately the 80th percentile on the Uniform Bar Examination."
    )

    assert _metric_evidence_alignment_reason(
        "percentile", subclaim, scaled_score_quote, "supports"
    ) is not None
    assert _metric_evidence_alignment_reason(
        "percentile", subclaim, percentile_quote, "supports"
    ) is None
    assert _metric_evidence_alignment_reason(
        "percentile", subclaim, top_decile_quote, "supports"
    ) is None
    assert _metric_evidence_alignment_reason(
        "percentile", subclaim, different_percentile_quote, "supports"
    ) is not None
    # A separate subclaim about whether the exam was taken is not a percentile claim.
    assert _metric_evidence_alignment_reason(
        "percentile",
        "GPT-4 was evaluated on the Uniform Bar Examination.",
        scaled_score_quote,
        "supports",
    ) is None


def test_top_ten_percent_rank_wording_is_detected_without_a_structured_metric():
    subclaim = (
        "Notably, it passes a simulated version of the Uniform Bar Examination "
        "with a score in the top 10% of test takers (Table 1, Figure 4)."
    )
    scaled_score_quote = (
        "GPT-4 scores approximately 297 points, significantly in excess of the passing "
        "threshold for all UBE jurisdictions."
    )
    equivalent_percentile_quote = (
        "GPT-4 ranked among the 90th percentile of test takers on the Uniform Bar Examination."
    )

    assert _metric_family(None, subclaim) == "percentile"
    assert _metric_family("score", subclaim) == "percentile"
    assert _metric_evidence_alignment_reason(
        None, subclaim, scaled_score_quote, "supports"
    ) is not None
    assert _metric_evidence_alignment_reason(
        "score", subclaim, scaled_score_quote, "supports"
    ) is not None
    assert _metric_evidence_alignment_reason(
        None, subclaim, equivalent_percentile_quote, "supports"
    ) is None


def test_fallback_extraction_cannot_accept_katz_scaled_score_for_top_ten_percent_claim():
    claim = (
        "Notably, it passes a simulated version of the Uniform Bar Examination "
        "with a score in the top 10% of test takers (Table 1, Figure 4)."
    )
    original_document = Document(
        page_content="GPT-4 Technical Report. arXiv:2303.08774. Abstract. " + claim,
        metadata={
            "title": "GPT-4 Technical Report",
            "source": "gpt-4-technical-report.pdf",
            "url": "https://arxiv.org/abs/2303.08774",
            "arxiv_id": "2303.08774",
            "page_number": 1,
            "section_title": "Abstract",
            "element_type": "Text",
            "chunk_index": 0,
        },
    )
    scaled_score_quote = (
        "GPT-4 scores approximately 297 points, significantly in excess of the passing "
        "threshold for all UBE jurisdictions."
    )
    result, _ = _run(
        # Simulate the live GoogleAPIError path: structured extraction fails,
        # so the verifier copies the exact original-paper result sentence.
        scope=RuntimeError("simulated structured extraction failure"),
        qdrant_docs=[original_document],
        available_documents=["GPT-4 Technical Report"],
        user_query=f"Verify the claim from arXiv:2303.08774: {claim}",
        search_results=[{
            "title": (
                "GPT-4 Passes the Bar Exam by Daniel Martin Katz, Michael James "
                "Bommarito, Shang Gao, Pablo Arredondo :: SSRN"
            ),
            "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
            "content": "Experimental evaluation of GPT-4 across the UBE components.",
            "raw_content": scaled_score_quote,
            "published_date": "2023-03-29",
        }],
        assessments=[
            _model_evidence(
                "W1",
                relationship="supports",
                quote=scaled_score_quote,
                subclaim_ids=["C1"],
            )
        ],
    )

    assert result["claim_scope"]["extraction_status"].startswith(
        "fallback_source_sentence_after_failed:"
    )
    assert result["claim_scope"]["metric"] is None
    assert result["claim_scope"]["subclaims"] == [{"id": "C1", "text": claim}]
    katz_row = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W1" and "C1" in item["subclaim_ids"]
    )
    assert katz_row["quote_verified"] is True
    assert katz_row["verdict_eligible"] is False
    assert "scaled exam score is not" in katz_row["metric_alignment_reason"]
    assert result["claim_subclaim_outcomes"][0]["verdict"] == "inconclusive"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["verdict_eligible_evidence_count"] == 0


def test_bar_exam_verdict_cannot_be_supported_by_scaled_score_or_incomplete_named_study_comparison():
    from langchain_core.documents import Document

    claim = (
        "GPT-4 achieved approximately the 90th percentile on the Uniform Bar Examination."
    )
    original_document = Document(
        page_content=(
            "GPT-4 Technical Report. arXiv:2303.08774. "
            + claim
        ),
        metadata={
            "title": "GPT-4 Technical Report",
            "source": "gpt-4-technical-report.pdf",
            "page_number": 1,
            "section_title": "Abstract",
            "element_type": "Text",
            "chunk_index": 0,
        },
    )
    scope = {
        "claim_found": True,
        "claim_text": claim,
        "paper_title": "GPT-4 Technical Report",
        "paper_identifiers": ["arXiv:2303.08774"],
        "dataset": "Uniform Bar Examination",
        "model_or_method": "GPT-4",
        "metric": "percentile",
        "baseline_or_comparator": None,
        "conditions": None,
        "time_scope": None,
        "original_source_excerpt": claim,
        "subclaims": [
            {
                "id": "C1",
                "text": "GPT-4 was evaluated on the Uniform Bar Examination.",
            },
            {"id": "C2", "text": claim},
        ],
    }
    score_quote = (
        "GPT-4 scores approximately 297 points, significantly in excess of the passing "
        "threshold for all UBE jurisdictions."
    )
    population_quote = (
        "The comparison sample consisted of 2,000 examinees who completed the Uniform Bar "
        "Examination in the same administration."
    )
    method_quote = (
        "The examination was scored under the Uniform Bar Examination's scaled scoring system."
    )
    katz_content = " ".join([score_quote, population_quote, method_quote])
    assert _is_verifiable_evidence_excerpt(katz_content, score_quote)
    search_results = [
        {
            "title": (
                "GPT-4 Passes the Bar Exam by Daniel Martin Katz, Michael James Bommarito, "
                "Shang Gao, Pablo Arredondo :: SSRN"
            ),
            "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
            "content": "Primary study reporting a scaled UBE score.",
            "raw_content": katz_content,
            "published_date": "2023-03-29",
        },
        {
            "title": "Re-Evaluating GPT-4's Bar Exam Performance",
            "url": "https://law-ai.org/re-evaluating-gpt-4s-bar-exam-performance",
            "content": "A reassessment of GPT-4's bar-exam percentile estimate.",
            "raw_content": (
                "This study re-evaluates the GPT-4 bar exam performance using a different "
                "test-taker comparison population and discusses grading assumptions."
            ),
            "published_date": "2023-04-28",
        },
    ]
    user_query = (
        "Verify this claim from arXiv:2303.08774: GPT-4 achieved approximately the 90th "
        "percentile on the Uniform Bar Examination. Compare the findings of independent "
        'studies, particularly Katz et al., "GPT-4 passes the bar exam", and Martínez, '
        '"Re-evaluating GPT-4\'s bar exam performance". Distinguish the reported scaled '
        "score from percentile performance, compare test-taker populations and grading "
        "methodologies, and determine whether the 90th-percentile claim is supported."
    )
    result, _ = _run(
        scope=scope,
        qdrant_docs=[original_document],
        available_documents=["GPT-4 Technical Report"],
        user_query=user_query,
        search_results=search_results,
        assessments=[
            _model_evidence(
                "W2",
                relationship="supports",
                quote=score_quote,
                subclaim_ids=["C1", "C2"],
                population_excerpt=population_quote,
                methodology_excerpt=method_quote,
            )
        ],
    )

    katz_percentile = next(
        item for item in result["claim_evidence_matrix"]
        if item["evidence_id"] == "W2" and item.get("subclaim_ids") == ["C2"]
    )
    assert katz_percentile["quote_verification_available"] is True
    assert katz_percentile["quote_verified"] is True
    assert katz_percentile["verdict_eligible"] is False
    assert "scaled exam score is not" in katz_percentile["verdict_eligibility_reason"]
    assert katz_percentile["population_excerpt"] == population_quote
    assert katz_percentile["methodology_excerpt"] == method_quote

    coverage = {
        item["target"].split(":")[0]: item
        for item in result["claim_coverage"]["requested_study_coverage"]
    }
    assert coverage["Katz et al."]["status"] == "quote_verified_but_not_verdict_eligible"
    assert coverage["Martínez"]["status"] == "page_text_retrieved_but_no_quote_verified_assessment"
    assert result["claim_verdict_code"] == "inconclusive"
    assert result["claim_coverage"]["verdict_gating_reasons"]



def test_overall_verdict_uses_core_metric_subclaims_not_supporting_side_facts():
    outcomes = [
        {
            "subclaim_id": "C1",
            "text": "GPT-4 was evaluated on the Uniform Bar Examination.",
            "verdict": "supported",
            "evidence_ids": ["W1"],
        },
        {
            "subclaim_id": "C2",
            "text": "GPT-4 achieved approximately the 90th percentile on the UBE.",
            "verdict": "inconclusive",
            "evidence_ids": [],
        },
    ]
    side_fact_only_matrix = [
        {
            "evidence_id": "W1",
            "relationship": "supports",
            "subclaim_ids": ["C1"],
            "verdict_eligible": True,
        }
    ]

    # Without the claim's metric focus, the unrelated supported side fact can
    # make a compound claim appear partially supported.
    assert _overall_verdict(outcomes, side_fact_only_matrix) == "partially_supported"

    # With percentile as the asserted metric, C1 must not lift the result.
    assert _overall_verdict(
        outcomes,
        side_fact_only_matrix,
        core_subclaim_ids=["C2"],
    ) == "inconclusive"

    percentile_contradiction_matrix = side_fact_only_matrix + [{
        "evidence_id": "W2",
        "relationship": "contradicts",
        "subclaim_ids": ["C2"],
        "verdict_eligible": True,
    }]
    assert _overall_verdict(
        outcomes,
        percentile_contradiction_matrix,
        core_subclaim_ids=["C2"],
    ) == "contradicted"
