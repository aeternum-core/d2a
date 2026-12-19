import { CheckCircle2, Clock, FileCode2, Archive } from "lucide-react";

const STYLES: Record<string, { label: string; cls: string; icon: typeof CheckCircle2 }> = {
  draft: {
    label: "Draft",
    cls: "bg-slate-800/80 text-slate-300 border-slate-700",
    icon: FileCode2,
  },
  tested: {
    label: "Tested",
    cls: "bg-cyan-500/10 text-cyan-300 border-cyan-500/30",
    icon: Clock,
  },
  approved: {
    label: "Approved",
    cls: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
    icon: CheckCircle2,
  },
  superseded: {
    label: "Superseded",
    cls: "bg-amber-500/10 text-amber-300 border-amber-500/30",
    icon: Archive,
  },
};

export function StatusBadge({ status }: { status: string }) {
  const s = STYLES[status] ?? {
    label: status,
    cls: "bg-slate-800 text-slate-300 border-slate-700",
    icon: FileCode2,
  };
  const Icon = s.icon;
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border ${s.cls}`}
    >
      <Icon className="w-3 h-3" />
      {s.label}
    </span>
  );
}

export function OutcomeBadge({ outcome }: { outcome: string }) {
  const map: Record<string, string> = {
    TP: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
    TN: "bg-sky-500/15 text-sky-300 border-sky-500/35",
    FP: "bg-rose-500/15 text-rose-300 border-rose-500/35",
    FN: "bg-amber-500/15 text-amber-300 border-amber-500/35",
    ERROR: "bg-red-600/20 text-red-300 border-red-500/40",
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold border ${
        map[outcome] ?? "bg-slate-800 text-slate-300 border-slate-700"
      }`}
    >
      {outcome}
    </span>
  );
}
