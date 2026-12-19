interface ConfusionMatrixProps {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export function ConfusionMatrix({ tp, fp, tn, fn }: ConfusionMatrixProps) {
  return (
    <div className="grid grid-cols-3 gap-2 text-center">
      <div />
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 py-1">
        Pred: Positive
      </div>
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 py-1">
        Pred: Negative
      </div>

      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 flex items-center justify-end pr-2">
        Actual: Pos
      </div>
      <div className="rounded-lg p-4 bg-emerald-500/12 border border-emerald-500/35">
        <div className="text-2xl font-bold font-mono text-emerald-300">{tp}</div>
        <div className="text-[11px] text-emerald-200/80 mt-0.5">True Positive</div>
      </div>
      <div className="rounded-lg p-4 bg-amber-500/12 border border-amber-500/35">
        <div className="text-2xl font-bold font-mono text-amber-300">{fn}</div>
        <div className="text-[11px] text-amber-200/80 mt-0.5">False Negative</div>
      </div>

      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 flex items-center justify-end pr-2">
        Actual: Neg
      </div>
      <div className="rounded-lg p-4 bg-rose-500/12 border border-rose-500/35">
        <div className="text-2xl font-bold font-mono text-rose-300">{fp}</div>
        <div className="text-[11px] text-rose-200/80 mt-0.5">False Positive</div>
      </div>
      <div className="rounded-lg p-4 bg-sky-500/12 border border-sky-500/35">
        <div className="text-2xl font-bold font-mono text-sky-300">{tn}</div>
        <div className="text-[11px] text-sky-200/80 mt-0.5">True Negative</div>
      </div>
    </div>
  );
}
