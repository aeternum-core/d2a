import { HelpCircle } from "lucide-react";

interface MetricCardProps {
  label: string;
  value: string;
  subtext?: string;
  tooltip?: string;
  accent?: "cyan" | "emerald" | "blue" | "amber" | "rose" | "slate";
}

const ACCENT_MAP: Record<string, string> = {
  cyan: "text-cyan-300",
  emerald: "text-emerald-300",
  blue: "text-blue-300",
  amber: "text-amber-300",
  rose: "text-rose-300",
  slate: "text-slate-100",
};

export function MetricCard({
  label,
  value,
  subtext,
  tooltip,
  accent = "slate",
}: MetricCardProps) {
  return (
    <div className="glass-card rounded-xl p-4 flex flex-col justify-between hover:border-cyan-500/40 transition-colors">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {tooltip && (
          <span title={tooltip} className="text-slate-500 hover:text-cyan-300 cursor-help">
            <HelpCircle className="w-3.5 h-3.5" />
          </span>
        )}
      </div>
      <div className={`text-2xl font-bold font-mono mt-2 ${ACCENT_MAP[accent]}`}>{value}</div>
      {subtext && <div className="text-xs text-slate-400 mt-1.5 leading-snug">{subtext}</div>}
    </div>
  );
}
