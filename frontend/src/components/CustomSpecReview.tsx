import { AlertTriangle, Cpu, ShieldAlert, Wrench } from "lucide-react";
import type { CustomSpecProfile, ThresholdFieldSpec } from "../types/api";
import { ThresholdControls } from "./ThresholdControls";

interface CustomSpecReviewProps {
  agentName: string;
  onAgentNameChange: (name: string) => void;
  domainName: string;
  profile: CustomSpecProfile;
  parameterValues: Record<string, unknown>;
  parameterErrors: Record<string, string>;
  onParameterChange: (key: string, value: unknown) => void;
  onResetParameters: () => void;
}

export function CustomSpecReview({
  agentName,
  onAgentNameChange,
  domainName,
  profile,
  parameterValues,
  parameterErrors,
  onParameterChange,
  onResetParameters,
}: CustomSpecReviewProps) {
  const thresholdFields: ThresholdFieldSpec[] = (profile.parameters ?? []).map((p) => ({
    key: p.key,
    label: p.label,
    description: p.description ?? "",
    type: p.param_type,
    configurable: true,
    default: p.default,
    minimum: p.minimum ?? null,
    maximum: p.maximum ?? null,
    enum_values: p.enum_values ?? null,
  }));

  const hasUnsupported = (profile.unsupported_requirements?.length ?? 0) > 0;
  const hasDisclosure = Boolean(profile.external_integration_disclosure?.trim());

  return (
    <div className="space-y-5" data-testid="custom-spec-review">
      {/* Agent identity header */}
      <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="md:col-span-2 space-y-1.5">
          <label
            htmlFor="custom-agent-name-input"
            className="text-xs font-semibold uppercase tracking-wider text-slate-400"
          >
            Draft Agent Name
          </label>
          <input
            id="custom-agent-name-input"
            type="text"
            value={agentName}
            onChange={(e) => onAgentNameChange(e.target.value)}
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3.5 py-2 text-sm text-white focus:outline-none focus:border-cyan-500"
          />
        </div>
        <div className="space-y-1">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Inferred Domain
          </div>
          <div className="text-sm font-medium text-cyan-300 pt-1.5">{domainName}</div>
          <div className="text-[11px] font-mono text-slate-500">
            target: {profile.target_label_field} ({profile.positive_label} / {profile.negative_label})
          </div>
        </div>
      </div>

      {/* Unsupported requirements & integration limitations */}
      {(hasUnsupported || hasDisclosure) && (
        <div
          role="note"
          data-testid="unsupported-requirements-banner"
          className="rounded-xl bg-amber-500/10 border border-amber-500/40 p-4 space-y-2 text-xs text-amber-100"
        >
          <div className="flex items-center gap-2 font-semibold text-amber-200">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
            <span>Scope & Integration Limitations (Not Supported Automatically)</span>
          </div>
          {hasDisclosure && (
            <p className="text-amber-100/90 leading-relaxed">
              {profile.external_integration_disclosure}
            </p>
          )}
          {hasUnsupported && (
            <ul className="list-disc list-inside space-y-1 text-amber-200/90">
              {profile.unsupported_requirements.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Input & Output field schemas */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
            Input Fields ({profile.input_fields.length})
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase text-slate-500 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 text-left">Field</th>
                  <th className="py-1.5 text-left">Type</th>
                  <th className="py-1.5 text-left">Required</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {profile.input_fields.map((f) => (
                  <tr key={f.name}>
                    <td className="py-2 pr-2">
                      <div className="font-mono text-slate-200">{f.name}</div>
                      <div className="text-[10px] text-slate-500">{f.label}</div>
                    </td>
                    <td className="py-2 font-mono text-cyan-300">{f.field_type}</td>
                    <td className="py-2 text-slate-400">{f.required ? "yes" : "optional"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
            Output Fields ({profile.output_fields.length})
          </h4>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase text-slate-500 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 text-left">Field</th>
                  <th className="py-1.5 text-left">Type</th>
                  <th className="py-1.5 text-left">Required</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {profile.output_fields.map((f) => (
                  <tr key={f.name}>
                    <td className="py-2 pr-2">
                      <div className="font-mono text-slate-200">{f.name}</div>
                      <div className="text-[10px] text-slate-500">{f.label}</div>
                    </td>
                    <td className="py-2 font-mono text-emerald-300">{f.field_type}</td>
                    <td className="py-2 text-slate-400">{f.required ? "yes" : "optional"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Capability pipeline DAG */}
      <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-cyan-400" />
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Composed Allowlisted Capability Pipeline ({profile.capabilities_plan.length} steps)
          </h4>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
          {profile.capabilities_plan.map((step) => (
            <div
              key={step.step_id}
              className="rounded-lg bg-slate-950/75 border border-slate-800 p-3 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-mono text-cyan-400">
                  Step {step.order} · {step.step_id}
                </span>
                <Wrench className="w-3 h-3 text-slate-500" />
              </div>
              <div className="font-mono text-slate-200 mt-1">{step.capability_id}</div>
              {step.depends_on.length > 0 && (
                <div className="text-[10px] text-slate-500 mt-1">
                  depends_on: {step.depends_on.join(", ")}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Configurable parameters via shared ThresholdControls */}
      {thresholdFields.length > 0 && (
        <ThresholdControls
          fields={thresholdFields}
          values={parameterValues}
          errors={parameterErrors}
          onChange={onParameterChange}
          onReset={onResetParameters}
        />
      )}

      {/* Declarative rules preview */}
      <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-amber-400" />
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Declarative Rules ({profile.rules.length}) — Zero Arbitrary Code
          </h4>
        </div>
        {profile.rules.length === 0 ? (
          <p className="text-xs text-slate-400">No declarative rules defined.</p>
        ) : (
          <div className="space-y-2">
            {profile.rules.map((r) => (
              <div
                key={r.rule_id}
                className="rounded-lg bg-slate-950/75 border border-slate-800 px-3 py-2.5 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
              >
                <div>
                  <div className="font-medium text-slate-200">{r.description}</div>
                  <div className="font-mono text-[11px] text-slate-400 mt-0.5">
                    {r.field} <span className="text-cyan-300">{r.operator}</span>{" "}
                    {r.compare_param
                      ? `param:${r.compare_param}`
                      : r.compare_field
                      ? `field:${r.compare_field}`
                      : JSON.stringify(r.compare_value ?? null)}
                  </div>
                </div>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-amber-300 border border-slate-700 shrink-0 w-fit">
                  {r.effect}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
