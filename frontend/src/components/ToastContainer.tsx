import { CheckCircle2, Info, X, AlertCircle } from "lucide-react";
import { useApp } from "../context/AppContext";

export function ToastContainer() {
  const { toasts, dismissToast } = useApp();
  if (toasts.length === 0) return null;

  return (
    <div className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-sm w-full pointer-events-none">
      {toasts.map((t) => {
        const icon =
          t.type === "success" ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
          ) : t.type === "error" ? (
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          ) : (
            <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
          );
        const border =
          t.type === "success"
            ? "border-emerald-500/40"
            : t.type === "error"
            ? "border-rose-500/40"
            : "border-cyan-500/40";
        return (
          <div
            key={t.id}
            role="status"
            className={`pointer-events-auto glass-card rounded-lg p-3.5 shadow-2xl border ${border} flex items-start gap-3`}
          >
            {icon}
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium text-slate-100">{t.title}</p>
              {t.description && (
                <p className="text-xs text-slate-400 mt-0.5 break-words">{t.description}</p>
              )}
            </div>
            <button
              onClick={() => dismissToast(t.id)}
              aria-label="Dismiss notification"
              className="text-slate-500 hover:text-slate-200 transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
