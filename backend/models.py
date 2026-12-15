from typing import Literal

from pydantic import BaseModel, Field


class BtwRouteDecision(BaseModel):
    needs_web_search: bool


class RouterDecision(BaseModel):
    route: Literal["retrieve", "verify_claim", "direct_answer"]


class EvidenceCoverageItem(BaseModel):
    """Coverage status for one fact or sub-question in the user's request."""

    requested_part: str
    status: Literal["supported", "partially_supported", "missing", "conflicting"]
    reason: str = ""


class RelevancyDecision(BaseModel):
    is_relevant: bool
    reason: str
    coverage: list[EvidenceCoverageItem] = Field(default_factory=list)


class AnswerClaimAssessment(BaseModel):
    """One factual statement checked against one exact retrieved source passage."""

    claim: str
    status: Literal["supported", "unsupported", "conflicting", "uncertain"]
    evidence_id: str = ""
    evidence_excerpt: str = ""
    reason: str = ""
    # A basic arithmetic expression is required when a result is derived rather
    # than copied directly from the supporting passage.
    calculation_expression: str = ""


class GroundedAnswerAssessment(BaseModel):
    """Structured check of every factual claim in a grounded draft answer."""

    all_claims_reviewed: bool = False
    assessments: list[AnswerClaimAssessment] = Field(default_factory=list)
    summary: str = ""


class ClaimSubclaim(BaseModel):
    id: str
    text: str


class ClaimScopeExtraction(BaseModel):
    """Narrow, source-grounded representation of the proposition under review."""

    claim_found: bool
    claim_text: str = ""
    paper_title: str | None = None
    paper_identifiers: list[str] = Field(default_factory=list)
    dataset: str | None = None
    model_or_method: str | None = None
    model_version: str | None = None
    metric: str | None = None
    baseline_or_comparator: str | None = None
    conditions: str | None = None
    time_scope: str | None = None
    original_source_excerpt: str | None = None
    subclaims: list[ClaimSubclaim] = Field(default_factory=list)


class ClaimEvidenceAssessment(BaseModel):
    """One source/subclaim relationship accepted only after deterministic quote validation.

    The same evidence_id may occur in multiple records when a source tests different
    subclaims. Conflicting classifications for the same source/subclaim pair are
    marked ambiguous and excluded from verdict calculation.
    """

    evidence_id: str
    relationship: Literal[
        "original_source",
        "supports",
        "contradicts",
        "qualifies",
        "reproduces",
        "fails_to_reproduce",
        "unrelated",
    ]
    directness: Literal["direct", "indirect", "background"]
    subclaim_ids: list[str] = Field(default_factory=list)
    evidence_excerpt: str = ""
    assessment: str = ""
    # Optional methodology context; the application accepts these only when
    # they are exact, contiguous quotations from the source-page text.
    population_excerpt: str = ""
    methodology_excerpt: str = ""
    study_design: Literal[
        "experimental",
        "observational",
        "theoretical",
        "benchmark",
        "replication",
        "survey_or_review",
        "secondary_summary",
        "documentation",
        "other",
        "unknown",
    ] = "unknown"


class ClaimSubclaimAssessment(BaseModel):
    subclaim_id: str
    verdict: Literal[
        "supported",
        "contradicted",
        "partially_supported",
        "inconclusive",
    ]
    evidence_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class ClaimVerificationAssessment(BaseModel):
    """Structured analysis; final verdict is recalculated from verified direct evidence."""

    verdict: Literal[
        "supported",
        "contradicted",
        "partially_supported",
        "inconclusive",
    ]
    summary: str = ""
    evidence_assessments: list[ClaimEvidenceAssessment] = Field(default_factory=list)
    subclaim_assessments: list[ClaimSubclaimAssessment] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

class ClaimEvidenceSemanticAuditItem(BaseModel):
    """Second-pass semantic check for one source/subclaim relationship."""

    pair_id: str
    status: Literal["confirmed", "rejected", "uncertain"]
    reason: str = ""


class ClaimEvidenceSemanticAudit(BaseModel):
    """Review completeness and disposition for every verdict candidate pair."""

    all_pairs_reviewed: bool = False
    assessments: list[ClaimEvidenceSemanticAuditItem] = Field(default_factory=list)
    summary: str = ""
