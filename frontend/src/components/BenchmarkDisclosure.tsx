import { AlertTriangle } from "lucide-react";

export const SYNTHETIC_BENCHMARK_DISCLOSURE =
  "Demonstration benchmark using synthetic test cases. Results are in-sample verification and do not represent real-world accuracy or production validation.";

interface BenchmarkDisclosureProps {
  extraNote?: string;
}

export function BenchmarkDisclosure({ extraNote }: BenchmarkDisclosureProps) {
  return (
    <div
      role="note"
      data-testid="synthetic-benchmark-disclosure"
      className="rounded-xl bg-amber-500/10 border border-amber-500/35 px-4 py-3 flex items-start gap-2.5 text-xs text-amber-100"
    >
      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
      <div className="space-y-0.5 leading-relaxed">
        <p className="font-medium">{SYNTHETIC_BENCHMARK_DISCLOSURE}</p>
        {extraNote && <p className="text-amber-200/80">{extraNote}</p>}
      </div>
    </div>
  );
}
