import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert } from "lucide-react";
import type { ResolvedAssessmentStatus } from "../lib/assessmentStatus";

interface AssessmentStatusBadgeProps {
  status: ResolvedAssessmentStatus;
  showDetail?: boolean;
}

export function AssessmentStatusBadge({
  status,
  showDetail = false,
}: AssessmentStatusBadgeProps) {
  const styles: Record<ResolvedAssessmentStatus["kind"], string> = {
    indeterminate: "bg-amber-500/15 text-amber-200 border-amber-500/40",
    risk: "bg-rose-500/15 text-rose-200 border-rose-500/40",
    clear: "bg-emerald-500/10 text-emerald-200 border-emerald-500/35",
    unknown: "bg-slate-800 text-slate-300 border-slate-700",
  };

  const Icon =
    status.kind === "indeterminate"
      ? AlertTriangle
      : status.kind === "risk"
      ? ShieldAlert
      : status.kind === "clear"
      ? CheckCircle2
      : HelpCircle;

  return (
    <div className="inline-flex flex-col gap-0.5">
      <span
        className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium border w-fit ${styles[status.kind]}`}
      >
        <Icon className="w-3 h-3 shrink-0" />
        <span>{status.label}</span>
      </span>
      {showDetail && (
        <span className="text-[11px] text-slate-400 leading-snug">{status.detail}</span>
      )}
    </div>
  );
}
