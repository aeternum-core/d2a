/**
 * Single authoritative status-resolution helper for D2A assessment outputs.
 *
 * Safety priority:
 * 1. Indeterminate / Needs Review — whenever uncertainty_flagged is true or
 *    risk_category / risk_classification / compliance_status signals
 *    indeterminate or insufficient evidence. ALWAYS overrides a false risk Boolean.
 * 2. Risk Detected — sufficiently supported positive prediction.
 * 3. No Risk Detected — ONLY when sufficiently supported and negative.
 * 4. Unknown — when required evidence is missing or response is malformed.
 */

export type AssessmentStatusKind = "indeterminate" | "risk" | "clear" | "unknown";

export interface ResolvedAssessmentStatus {
  kind: AssessmentStatusKind;
  label: string;
  detail: string;
}

export interface AssessmentReportLike {
  uncertainty_flagged?: boolean | null;
  risk_category?: string | null;
  risk_classification?: string | null;
  summary?: string | null;
  missing_data_flags?: string[] | null;
  compliance_status?: string | null;
  is_spoilage_risk?: boolean | null;
  is_bottleneck?: boolean | null;
}

const INDETERMINATE_PATTERN = /indeterminate|insufficient/i;

export function resolveAssessmentStatus(
  report: AssessmentReportLike | null | undefined,
  predictedLabel: boolean | null | undefined,
  options?: {
    positiveLabel?: string;
    negativeLabel?: string;
    complianceStatus?: string | null;
  }
): ResolvedAssessmentStatus {
  const posLabel = options?.positiveLabel?.trim() || "Risk Detected";
  const negLabel = options?.negativeLabel?.trim() || "No Risk Detected";

  if (!report || typeof report !== "object") {
    return {
      kind: "unknown",
      label: "Unknown",
      detail: "Assessment report missing or malformed — cannot determine status.",
    };
  }

  const riskCat = typeof report.risk_category === "string" ? report.risk_category : "";
  const riskClass = typeof report.risk_classification === "string" ? report.risk_classification : "";
  const compStatus =
    typeof options?.complianceStatus === "string"
      ? options.complianceStatus
      : typeof report.compliance_status === "string"
      ? report.compliance_status
      : "";

  const isUncertaintyFlagged = report.uncertainty_flagged === true;
  const isIndeterminateCategory =
    INDETERMINATE_PATTERN.test(riskCat) ||
    INDETERMINATE_PATTERN.test(riskClass) ||
    INDETERMINATE_PATTERN.test(compStatus);

  // Priority 1: Indeterminate / Insufficient Evidence ALWAYS beats false booleans.
  if (isUncertaintyFlagged || isIndeterminateCategory) {
    return {
      kind: "indeterminate",
      label: "Indeterminate — Needs Review",
      detail: "Insufficient evidence — manual review required.",
    };
  }

  // Determine supported boolean outcome strictly (never coerce undefined/null to false)
  let outcome: boolean | null = null;
  if (typeof predictedLabel === "boolean") {
    outcome = predictedLabel;
  } else if (typeof report.is_spoilage_risk === "boolean") {
    outcome = report.is_spoilage_risk;
  } else if (typeof report.is_bottleneck === "boolean") {
    outcome = report.is_bottleneck;
  }

  // Priority 4: Unknown if outcome is missing/non-boolean
  if (outcome === null) {
    return {
      kind: "unknown",
      label: "Unknown",
      detail: "Required assessment outcome is unavailable.",
    };
  }

  // Priority 2: Supported risk detected
  if (outcome === true) {
    return {
      kind: "risk",
      label: posLabel,
      detail: "Supported risk indicator detected under configured criteria.",
    };
  }

  // Priority 3: Supported negative (only reached when NOT uncertain/indeterminate)
  return {
    kind: "clear",
    label: negLabel,
    detail: "No risk detected under configured criteria with sufficient evidence.",
  };
}
