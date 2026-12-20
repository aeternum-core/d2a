import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { formatCurrencyINR, formatLatency, formatPercent } from "../lib/api";
import { resolveAssessmentStatus } from "../lib/assessmentStatus";
import { SYNTHETIC_BENCHMARK_DISCLOSURE } from "../components/BenchmarkDisclosure";

const mockDomains = [
  {
    id: "cold_chain_monitoring",
    name: "Cold Chain Monitoring",
    description: "Evaluates refrigerated supply-chain shipments for spoilage risk.",
    capabilities: ["temperature_analysis", "exposure_risk", "compliance_check"],
    demo_prompt: "Monitor refrigerated shipments for temperature excursions and spoilage risk.",
    example_feedback: "Require sensor calibration and exposure ratio >= 1.0.",
    dataset_name: "cold_chain_synthetic_v1",
    dataset_case_count: 12,
    dataset_disclosure: "Synthetic 12-case cold-chain dataset.",
    label_positive: "Spoilage Risk",
    label_negative: "Within Limits",
    tools: [
      {
        tool_id: "analyze_temperature_excursion",
        name: "Analyze Temperature Excursion",
        description: "Detects excursions.",
        domain_id: "cold_chain_monitoring",
        stage: "analyze",
        capability_tags: ["temperature_analysis"],
      },
    ],
    threshold_fields: [
      {
        key: "exposure_ratio_threshold",
        label: "Exposure Ratio Threshold",
        description: "Thermal budget ratio cutoff.",
        type: "number",
        configurable: true,
        default: 0.65,
        minimum: 0.1,
        maximum: 5.0,
      },
      {
        key: "require_sensor_calibration",
        label: "Require Sensor Calibration",
        description: "Gate alerts on verified logger calibration.",
        type: "boolean",
        configurable: true,
        default: false,
      },
    ],
    default_v1_thresholds: {
      exposure_ratio_threshold: 0.65,
      require_sensor_calibration: false,
    },
  },
  {
    id: "urban_waterlogging",
    name: "Urban Waterlogging Analysis",
    description: "Analyzes urban road waterlogging using rainfall, slope, and culvert capacity.",
    capabilities: ["rainfall_analysis", "elevation_analysis", "culvert_capacity"],
    demo_prompt: "Analyze recurring urban road waterlogging during heavy rainfall.",
    example_feedback: "Reduce false positives and require drainage connectivity.",
    dataset_name: "urban_waterlogging_synthetic_v1",
    dataset_case_count: 12,
    dataset_disclosure: "Synthetic 12-case urban waterlogging dataset.",
    label_positive: "Bottleneck",
    label_negative: "Normal",
    tools: [
      {
        tool_id: "analyze_rainfall_data",
        name: "Analyze Rainfall Data",
        description: "Evaluates rainfall stress.",
        domain_id: "urban_waterlogging",
        stage: "analyze",
        capability_tags: ["rainfall_analysis"],
      },
    ],
    threshold_fields: [
      {
        key: "bottleneck_dcr_threshold",
        label: "Bottleneck Dcr Threshold",
        description: "Hydraulic demand-to-capacity ratio.",
        type: "number",
        configurable: true,
        default: 0.75,
        minimum: 0.3,
        maximum: 3.0,
      },
    ],
    default_v1_thresholds: {
      bottleneck_dcr_threshold: 0.75,
    },
  },
];

const mockHealth = {
  status: "ok",
  service: "D2A AI Platform API",
  version: "1.0.0",
  database: { connected: true, configured: true, dialect: "postgresql", schema_initialized: true },
  llm: {
    mode: "deterministic_dev",
    configured: true,
    is_live_llm: false,
    model: null,
    notice: "Explicit deterministic development mode.",
  },
  dataset: { loaded: true, dataset_name: "urban_waterlogging_synthetic_v1", case_count: 12, total_cases: 24 },
  domains_registered: 2,
  tools_registered: 11,
  synthetic_disclosure:
    "Benchmarks use synthetic prototype datasets per registered domain.",
};

const mockBuilt = {
  agent: {
    id: "11111111-1111-1111-1111-111111111111",
    name: "Urban Waterlogging Analysis Agent",
    domain: "Urban Waterlogging Analysis",
    problem_description: "Analyze urban waterlogging bottlenecks",
    status: "draft",
    active_version_id: "22222222-2222-2222-2222-222222222222",
    approved_version_id: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    version_count: 1,
    latest_version_number: 1,
  },
  version: {
    id: "22222222-2222-2222-2222-222222222222",
    agent_id: "11111111-1111-1111-1111-111111111111",
    version_number: 1,
    parent_version_id: null,
    change_summary: "Initial v1",
    status: "draft",
    execution_mode: "deterministic_dev",
    created_at: "2026-01-01T00:00:00Z",
    approved_at: null,
    agent_spec: null,
    domain_understanding: null,
    evaluation_criteria: [],
    latest_run: null,
  },
  domain_understanding: {
    domain: "Urban Waterlogging Analysis",
    problem_definition: "Identify drainage bottlenecks in urban roads.",
    objectives: ["Evaluate rainfall and culvert capacity."],
    expected_outputs: ["Structured report"],
    available_data: ["Rainfall records"],
    relevant_entities: ["Culvert"],
    required_capabilities: ["rainfall analysis"],
    constraints: ["No fabricated metrics"],
    assumptions: ["Linear blockage"],
    missing_information: [],
    success_conditions: ["All tools invoked"],
    risks_and_limitations: ["Synthetic dataset"],
  },
  agent_spec: {
    agent_name: "Urban Waterlogging Analysis Agent",
    domain: "Urban Waterlogging Analysis",
    domain_id: "urban_waterlogging",
    version_label: "v1",
    problem_statement: "Identify drainage bottlenecks.",
    objective: "Analyze urban waterlogging.",
    objectives: ["Analyze rainfall"],
    instructions: "Use deterministic tools.",
    selected_tools: ["analyze_rainfall_data", "check_culvert_capacity"],
    tool_descriptions: {
      analyze_rainfall_data: "Analyzes rainfall intensity and duration.",
      check_culvert_capacity: "Computes culvert DCR.",
    },
    workflow_steps: [
      {
        step_id: "step_1",
        order: 1,
        name: "Analyze Rainfall Data",
        tool_name: "analyze_rainfall_data",
        description: "Rainfall stress.",
        required: true,
      },
    ],
    thresholds: {
      bottleneck_dcr_threshold: 0.75,
      rainfall_alone_can_trigger: true,
    },
    decision_rules: ["DCR >= 0.75"],
    constraints: ["No fake data"],
    safety_requirements: ["Allowlisted tools only"],
    input_schema: {},
    expected_output_schema: {},
  },
  evaluation_criteria: [
    {
      id: "33333333-3333-3333-3333-333333333333",
      agent_version_id: "22222222-2222-2222-2222-222222222222",
      name: "Core Analytical Tools Executed",
      criterion_type: "tool_used",
      description: "Verifies required tools invoked.",
      required: true,
      weight: 1.5,
      config: {},
      created_at: "2026-01-01T00:00:00Z",
    },
  ],
  execution_mode: "deterministic_dev",
  llm_mode_notice: "Deterministic Development Mode.",
  workflow_steps_executed: [
    "understand_domain",
    "select_tools",
    "generate_evals",
    "compile_agent_v1",
  ],
  estimated_build_cost_inr: 0,
  token_usage: {},
};

const mockRunV1 = {
  id: "44444444-4444-4444-4444-444444444444",
  agent_id: mockBuilt.agent.id,
  agent_version_id: mockBuilt.version.id,
  run_type: "benchmark",
  dataset_name: "urban_waterlogging_synthetic_v1",
  dataset_case_count: 12,
  status: "completed",
  execution_mode: "deterministic_tools",
  started_at: "2026-01-01T00:00:00Z",
  completed_at: "2026-01-01T00:00:01Z",
  duration_ms: 42.5,
  error_message: null,
  created_at: "2026-01-01T00:00:01Z",
  metrics: {
    total_cases: 12,
    completed_cases: 12,
    failed_cases: 0,
    true_positives: 6,
    false_positives: 4,
    true_negatives: 2,
    false_negatives: 0,
    accuracy: 0.6667,
    precision: 0.6,
    recall: 1.0,
    f1_score: 0.75,
    task_completion_rate: 1.0,
    evaluation_score: 90.0,
    passed_checks: 54,
    total_applicable_checks: 60,
    average_latency_ms: 3.5,
    total_duration_ms: 42.5,
    missing_evidence_count: 1,
    evidence_completeness_rate: 91.67,
    unsupported_claims_count: 0,
    estimated_cost_inr: 0.0,
    cost_source: "deterministic_tool_only",
    pricing_assumptions: {},
    criterion_breakdown: [
      { name: "Core Tools", criterion_type: "tool_used", passed: 12, failed: 0, total: 12, pass_rate: 100 },
    ],
    undefined_metrics: [],
  },
};

describe("API formatting helpers", () => {
  it("formats percentages, INR, and latency safely", () => {
    expect(formatPercent(0.75)).toBe("75.0%");
    expect(formatPercent(91.5, true)).toBe("91.5%");
    expect(formatPercent(null)).toBe("N/A");
    expect(formatCurrencyINR(0)).toBe("₹0.00");
    expect(formatLatency(4.25)).toBe("4.25 ms");
    expect(formatLatency(0.5)).toBe("500 µs");
  });
});

describe("Assessment status resolution safety priority", () => {
  it("prioritizes indeterminate over false risk booleans", () => {
    const res = resolveAssessmentStatus(
      {
        uncertainty_flagged: true,
        risk_category: "indeterminate_needs_qa",
        is_spoilage_risk: false,
      },
      false,
      { positiveLabel: "Spoilage Risk", negativeLabel: "Within Limits" }
    );
    expect(res.kind).toBe("indeterminate");
    expect(res.label).toBe("Indeterminate — Needs Review");
    expect(res.detail).toMatch(/Insufficient evidence/i);
    expect(res.label).not.toMatch(/Safe|Normal|Within Limits|No Risk/i);
  });

  it("handles confirmed risk, confirmed no-risk, and malformed/missing reports", () => {
    const risk = resolveAssessmentStatus(
      { uncertainty_flagged: false, risk_category: "high_spoilage_risk", is_spoilage_risk: true },
      true,
      { positiveLabel: "Spoilage Risk", negativeLabel: "Within Limits" }
    );
    expect(risk.kind).toBe("risk");
    expect(risk.label).toBe("Spoilage Risk");

    const clear = resolveAssessmentStatus(
      { uncertainty_flagged: false, risk_category: "within_configured_limits", is_spoilage_risk: false },
      false,
      { positiveLabel: "Spoilage Risk", negativeLabel: "Within Limits" }
    );
    expect(clear.kind).toBe("clear");
    expect(clear.label).toBe("Within Limits");

    const missing = resolveAssessmentStatus(null, undefined);
    expect(missing.kind).toBe("unknown");
    expect(missing.label).toBe("Unknown");
  });
});

describe("D2A Frontend Workflows", () => {
  beforeEach(() => {
    localStorage.clear();
    window.history.pushState({}, "", "/builder");
    vi.restoreAllMocks();
  });

  it("discovers domains dynamically, selects domain, validates thresholds, and sends domain_id", async () => {
    let capturedBody: Record<string, unknown> | null = null;
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/agents/build") && init?.method === "POST") {
        capturedBody = JSON.parse(String(init.body));
        return new Response(JSON.stringify(mockBuilt), { status: 201 });
      }
      if (url.includes(`/agents/${mockBuilt.agent.id}`)) {
        return new Response(
          JSON.stringify({
            ...mockBuilt.agent,
            versions: [{ ...mockBuilt.version, agent_spec: mockBuilt.agent_spec, domain_understanding: mockBuilt.domain_understanding, evaluation_criteria: mockBuilt.evaluation_criteria, latest_run: null }],
          }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);

    // Open secondary Registered Reference Domains tab
    await user.click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));

    // Both domains dynamically discovered
    await waitFor(() => {
      expect(screen.getByRole("radio", { name: /Cold Chain Monitoring/i })).toBeInTheDocument();
      expect(screen.getByRole("radio", { name: /Urban Waterlogging Analysis/i })).toBeInTheDocument();
    });

    // Select Cold Chain and open threshold controls
    await user.click(screen.getByRole("radio", { name: /Cold Chain Monitoring/i }));
    await user.click(screen.getByRole("button", { name: /Load Cold Chain Monitoring Demo Prompt/i }));
    expect(fetchMock).not.toHaveBeenCalledWith(expect.stringContaining("/agents/build"), expect.anything());

    await user.click(screen.getByRole("button", { name: /Customize Domain Thresholds/i }));
    const ratioInput = screen.getByLabelText(/Exposure Ratio Threshold/i);

    // Invalid out-of-range value blocks build with validation error
    await user.clear(ratioInput);
    await user.type(ratioInput, "99");
    await user.click(screen.getByRole("button", { name: /Build Agent/i }));
    await waitFor(() => {
      expect(screen.getByText(/Must be at most 5/i)).toBeInTheDocument();
    });
    expect(capturedBody).toBeNull();

    // Valid override submits explicit domain_id + thresholds
    await user.clear(ratioInput);
    await user.type(ratioInput, "0.85");
    await user.click(screen.getByRole("button", { name: /Build Agent/i }));
    await waitFor(() => {
      expect(screen.getByText("Core Analytical Tools Executed")).toBeInTheDocument();
    });
    expect(capturedBody).toMatchObject({
      domain_id: "cold_chain_monitoring",
      thresholds: { exposure_ratio_threshold: 0.85 },
    });
    expect(screen.getByText(SYNTHETIC_BENCHMARK_DISCLOSURE)).toBeInTheDocument();
  });

  it("handles empty domain registry and domain discovery failure cleanly", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: [] }), { status: 200 });
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const { unmount } = render(<App />);
    await userEvent.setup().click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));
    await waitFor(() => {
      expect(screen.getByText(/No domains are currently registered/i)).toBeInTheDocument();
    });
    unmount();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) {
        return new Response(JSON.stringify({ detail: "Registry unavailable" }), { status: 500 });
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    render(<App />);
    await userEvent.setup().click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));
    await waitFor(() => {
      expect(screen.getByText(/Unable to load registered domains/i)).toBeInTheDocument();
    });
  });

  it("displays clear API error state when build fails", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents/build") && init?.method === "POST") {
        return new Response(
          JSON.stringify({ detail: "DATABASE_URL is not configured." }),
          { status: 503 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));

    await waitFor(() => {
      expect(screen.getByRole("radio", { name: /Urban Waterlogging Analysis/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("radio", { name: /Urban Waterlogging Analysis/i }));
    await user.click(screen.getByRole("button", { name: /Load Urban Waterlogging Analysis Demo Prompt/i }));
    await user.click(screen.getByRole("button", { name: /Build Agent/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/DATABASE_URL is not configured/i);
    });
  });

  it("renders Agent Lab indeterminate status safely with compliance scope and disclosure", async () => {
    const ccAgent = {
      ...mockBuilt.agent,
      name: "Cold Chain Monitoring Agent",
      domain: "Cold Chain Monitoring",
    };
    localStorage.setItem("d2a_selected_agent_id", ccAgent.id);
    const agentDetail = {
      ...ccAgent,
      versions: [
        {
          ...mockBuilt.version,
          agent_spec: {
            ...mockBuilt.agent_spec,
            domain: "Cold Chain Monitoring",
            domain_id: "cold_chain_monitoring",
          },
          domain_understanding: mockBuilt.domain_understanding,
          evaluation_criteria: mockBuilt.evaluation_criteria,
          latest_run: mockRunV1,
        },
      ],
    };
    const indeterminateTrace = {
      id: "t-cc-10",
      run_id: mockRunV1.id,
      case_id: "CC-010",
      location_id: "SHP-BIO-010",
      ground_truth: false,
      predicted_label: false,
      outcome: "TN",
      input_summary: { location_name: "Missing Logger Transfer 5" },
      tools_invoked: ["analyze_temperature_excursion", "check_cold_chain_compliance"],
      tool_outputs: {
        check_cold_chain_compliance: { compliance_status: "insufficient_evidence" },
      },
      evidence_report: {
        summary: "Missing temperature telemetry.",
        uncertainty_flagged: true,
        risk_category: "indeterminate_needs_qa",
        is_spoilage_risk: false,
        regulatory_disclaimer: "Not a substitute for qualified food-safety decisions.",
        evidence_references: [{ ref_id: "COMP-1", source_tool: "check_cold_chain_compliance", statement: "Missing readings." }],
        alternative_hypotheses: ["Logger detached."],
        missing_data_flags: ["temperature_readings_c"],
      },
      missing_data_flags: ["temperature_readings_c"],
      criterion_results: [{ name: "Telemetry Uncertainty", criterion_type: "uncertainty_flagged", required: true, weight: 2, passed: true, applicable: true, score: 2, reason: "Flagged" }],
      all_criteria_passed: true,
      has_missing_evidence: true,
      unsupported_claims_count: 0,
      latency_ms: 2.1,
      error_message: null,
      created_at: "2026-01-01T00:00:01Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents")) return new Response(JSON.stringify([ccAgent]), { status: 200 });
      if (url.endsWith(`/agents/${ccAgent.id}`)) return new Response(JSON.stringify(agentDetail), { status: 200 });
      if (url.endsWith("/runs")) return new Response(JSON.stringify([mockRunV1]), { status: 200 });
      if (url.includes("/traces")) return new Response(JSON.stringify([indeterminateTrace]), { status: 200 });
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Agent Lab/i })[0]);

    await waitFor(() => {
      expect(screen.getByText("Missing Logger Transfer 5")).toBeInTheDocument();
    });
    expect(screen.getByText(SYNTHETIC_BENCHMARK_DISCLOSURE)).toBeInTheDocument();
    // MUST display Indeterminate — Needs Review even though predicted_label === false
    expect(screen.getByText("Indeterminate — Needs Review")).toBeInTheDocument();

    // Expand trace to verify detail, compliance scope note, and regulatory disclaimer
    await user.click(screen.getByText("Missing Logger Transfer 5"));
    await waitFor(() => {
      expect(screen.getByText(/Insufficient evidence — manual review required/i)).toBeInTheDocument();
      expect(screen.getByText(/Handling \/ logger compliance:/i)).toBeInTheDocument();
      expect(screen.getByText(/Not a substitute for qualified food-safety decisions/i)).toBeInTheDocument();
    });
  });

  it("submits optimization feedback, shows synthetic disclosure & diff, and approves v2", async () => {
    localStorage.setItem("d2a_selected_agent_id", mockBuilt.agent.id);
    const agentDetail = {
      ...mockBuilt.agent,
      versions: [
        {
          ...mockBuilt.version,
          agent_spec: mockBuilt.agent_spec,
          domain_understanding: mockBuilt.domain_understanding,
          evaluation_criteria: mockBuilt.evaluation_criteria,
          latest_run: mockRunV1,
        },
      ],
    };
    const mockOpt = {
      feedback_event_id: "fb-1",
      agent_id: mockBuilt.agent.id,
      source_version_id: mockBuilt.version.id,
      source_version_number: 1,
      generated_version_id: "55555555-5555-5555-5555-555555555555",
      generated_version_number: 2,
      v1_run_id: mockRunV1.id,
      v2_run_id: "66666666-6666-6666-6666-666666666666",
      failure_diagnosis: {
        summary: "4 false positives observed.",
        false_positive_cases: ["WL-007", "WL-008", "WL-009", "WL-011"],
        false_negative_cases: [],
        false_positive_analysis: "Triggered by rainfall alone and DCR < 1.0.",
        false_negative_analysis: "None.",
        failed_criteria_summary: [],
        missing_evidence_cases: ["WL-009"],
        root_causes: ["rainfall_alone_can_trigger enabled"],
        feedback_interpretation: "Prioritize precision",
        recommended_actions: ["Raise DCR to 1.0"],
        trade_offs: ["May lower recall on borderline cases."],
      },
      v1_config: mockBuilt.agent_spec,
      v2_config: { ...mockBuilt.agent_spec, version_label: "v2" },
      config_diff: [
        {
          field_path: "thresholds.bottleneck_dcr_threshold",
          category: "threshold",
          v1_value: 0.75,
          v2_value: 1.0,
          rationale: "Physical hydraulic overload threshold.",
        },
      ],
      change_summary: "Raised DCR threshold to 1.0.",
      v1_metrics: mockRunV1.metrics,
      v2_metrics: { ...mockRunV1.metrics, precision: 1.0, recall: 1.0, f1_score: 1.0, false_positives: 0, true_negatives: 6 },
      metric_deltas: [
        {
          metric: "precision",
          label: "Precision",
          v1_value: 0.6,
          v2_value: 1.0,
          absolute_change: 0.4,
          percentage_point_change: 40.0,
          unit: "%",
          improved: true,
          note: "Improved",
        },
      ],
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Deterministic Development Mode.",
      workflow_steps_executed: ["load_v1_traces", "diagnose_failures", "propose_agent_v2", "run_v2_tests"],
      no_change_justified: false,
    };

    const approveSpy = vi.fn().mockResolvedValue({
      agent_id: mockBuilt.agent.id,
      approved_version_id: mockOpt.generated_version_id,
      approved_version_number: 2,
      superseded_version_ids: [],
      status: "approved",
      approved_at: "2026-01-01T00:05:00Z",
      message: "Version v2 approved and set as active version.",
    });

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents")) return new Response(JSON.stringify([mockBuilt.agent]), { status: 200 });
      if (url.endsWith(`/agents/${mockBuilt.agent.id}`)) return new Response(JSON.stringify(agentDetail), { status: 200 });
      if (url.endsWith("/feedback-events")) return new Response(JSON.stringify([]), { status: 200 });
      if (url.endsWith("/optimize") && init?.method === "POST") {
        return new Response(JSON.stringify(mockOpt), { status: 200 });
      }
      if (url.endsWith("/approve") && init?.method === "POST") {
        const res = await approveSpy();
        return new Response(JSON.stringify(res), { status: 200 });
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);

    await waitFor(() => {
      expect(screen.getByText(/Source Baseline: v1/i)).toBeInTheDocument();
    });
    // BenchmarkDisclosure must appear on Source Baseline BEFORE optimizing
    expect(screen.getAllByTestId("synthetic-benchmark-disclosure")).toHaveLength(1);
    expect(screen.getByText(SYNTHETIC_BENCHMARK_DISCLOSURE)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Load Precision Feedback Example/i }));
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));

    await waitFor(() => {
      expect(screen.getByText(/thresholds\.bottleneck_dcr_threshold/i)).toBeInTheDocument();
    });
    // Single disclosure banner (no duplicate) when both baseline and comparison are visible
    expect(screen.getAllByTestId("synthetic-benchmark-disclosure")).toHaveLength(1);
    expect(screen.getByText("+40.0 pp")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Approve V2 as Active Version/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^Approve v2$/i }));

    await waitFor(() => {
      expect(approveSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("clears stale comparison and closes approval dialog when switching agents in Evolution", async () => {
    const agentA = {
      ...mockBuilt.agent,
      id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
      name: "Alpha Agent",
      domain: "Urban Waterlogging Analysis",
      active_version_id: "aa111111-1111-1111-1111-111111111111",
    };
    const agentB = {
      ...mockBuilt.agent,
      id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
      name: "Beta Agent",
      domain: "Cold Chain Monitoring",
      active_version_id: "bb111111-1111-1111-1111-111111111111",
    };
    const detailA = {
      ...agentA,
      versions: [
        {
          ...mockBuilt.version,
          id: "aa111111-1111-1111-1111-111111111111",
          agent_id: agentA.id,
          agent_spec: { ...mockBuilt.agent_spec, domain: agentA.domain, domain_id: "urban_waterlogging" },
          domain_understanding: mockBuilt.domain_understanding,
          evaluation_criteria: mockBuilt.evaluation_criteria,
          latest_run: { ...mockRunV1, agent_id: agentA.id, agent_version_id: "aa111111-1111-1111-1111-111111111111" },
        },
      ],
    };
    const detailB = {
      ...agentB,
      versions: [
        {
          ...mockBuilt.version,
          id: "bb111111-1111-1111-1111-111111111111",
          agent_id: agentB.id,
          agent_spec: { ...mockBuilt.agent_spec, domain: agentB.domain, domain_id: "cold_chain_monitoring" },
          domain_understanding: mockBuilt.domain_understanding,
          evaluation_criteria: mockBuilt.evaluation_criteria,
          latest_run: { ...mockRunV1, agent_id: agentB.id, agent_version_id: "bb111111-1111-1111-1111-111111111111" },
        },
      ],
    };

    const optA = {
      feedback_event_id: "fb-a",
      agent_id: agentA.id,
      source_version_id: "aa111111-1111-1111-1111-111111111111",
      source_version_number: 1,
      generated_version_id: "aa222222-2222-2222-2222-222222222222",
      generated_version_number: 2,
      v1_run_id: "ra-1",
      v2_run_id: "ra-2",
      failure_diagnosis: {
        summary: "Alpha false positives.",
        false_positive_cases: ["WL-007"],
        false_negative_cases: [],
        false_positive_analysis: "",
        false_negative_analysis: "",
        failed_criteria_summary: [],
        missing_evidence_cases: [],
        root_causes: ["Alpha root cause"],
        feedback_interpretation: "",
        recommended_actions: [],
        trade_offs: [],
      },
      v1_config: mockBuilt.agent_spec,
      v2_config: { ...mockBuilt.agent_spec, version_label: "v2" },
      config_diff: [
        {
          field_path: "thresholds.alpha_only_field",
          category: "threshold",
          v1_value: 0.75,
          v2_value: 1.0,
          rationale: "Alpha change.",
        },
      ],
      change_summary: "Alpha optimization summary.",
      v1_metrics: mockRunV1.metrics,
      v2_metrics: { ...mockRunV1.metrics, precision: 1.0 },
      metric_deltas: [],
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Deterministic Development Mode.",
      workflow_steps_executed: ["load_v1_traces", "diagnose_failures", "propose_agent_v2", "run_v2_tests"],
      no_change_justified: false,
    };

    const optB = {
      ...optA,
      feedback_event_id: "fb-b",
      agent_id: agentB.id,
      source_version_id: "bb111111-1111-1111-1111-111111111111",
      generated_version_id: "bb222222-2222-2222-2222-222222222222",
      failure_diagnosis: { ...optA.failure_diagnosis, summary: "Beta false positives.", root_causes: ["Beta root cause"] },
      config_diff: [
        {
          field_path: "thresholds.beta_only_field",
          category: "threshold",
          v1_value: 0.65,
          v2_value: 1.0,
          rationale: "Beta change.",
        },
      ],
      change_summary: "Beta optimization summary.",
    };

    const approveCalls: Array<{ agentId: string; versionId: string }> = [];
    localStorage.setItem("d2a_selected_agent_id", agentA.id);

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([agentA, agentB]), { status: 200 });
      }
      if (url.endsWith(`/agents/${agentA.id}`)) return new Response(JSON.stringify(detailA), { status: 200 });
      if (url.endsWith(`/agents/${agentB.id}`)) return new Response(JSON.stringify(detailB), { status: 200 });
      if (url.endsWith("/feedback-events")) return new Response(JSON.stringify([]), { status: 200 });
      if (url.endsWith(`/agents/${agentA.id}/optimize`) && init?.method === "POST") {
        return new Response(JSON.stringify(optA), { status: 200 });
      }
      if (url.endsWith(`/agents/${agentB.id}/optimize`) && init?.method === "POST") {
        return new Response(JSON.stringify(optB), { status: 200 });
      }
      const approveMatch = url.match(/\/agents\/([^/]+)\/versions\/([^/]+)\/approve$/);
      if (approveMatch && init?.method === "POST") {
        approveCalls.push({ agentId: approveMatch[1], versionId: approveMatch[2] });
        return new Response(
          JSON.stringify({
            agent_id: approveMatch[1],
            approved_version_id: approveMatch[2],
            approved_version_number: 2,
            superseded_version_ids: [],
            status: "approved",
            approved_at: "2026-01-01T00:05:00Z",
            message: "Approved.",
          }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);

    await waitFor(() => {
      expect(screen.getByText(/Alpha Agent · Turn real execution failures/i)).toBeInTheDocument();
    });

    // 1. Optimize Agent A and verify its comparison is visible
    await user.type(screen.getByLabelText(/Natural-Language Feedback/i), "Reduce false positives for alpha");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByText("thresholds.alpha_only_field")).toBeInTheDocument();
    });

    // 2. Open Agent A's approval dialog
    await user.click(screen.getByRole("button", { name: /Approve V2 as Active Version/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    // 3. Switch to Agent B
    await user.selectOptions(screen.getByLabelText(/^Agent:$/i), agentB.id);

    // 4. Verify Agent A's comparison disappears and old dialog closes
    await waitFor(() => {
      expect(screen.queryByText("thresholds.alpha_only_field")).not.toBeInTheDocument();
      expect(screen.queryByText("Alpha optimization summary.")).not.toBeInTheDocument();
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /Approve V2 as Active Version/i })).not.toBeInTheDocument();
    expect(approveCalls).toHaveLength(0);

    // 5. Optimize Agent B (feedback draft was cleared on switch, so enter Beta feedback) and verify approval binds to Agent B
    await user.type(screen.getByLabelText(/Natural-Language Feedback/i), "Reduce false positives for beta");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByText("thresholds.beta_only_field")).toBeInTheDocument();
    });
    expect(screen.queryByText("thresholds.alpha_only_field")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Approve V2 as Active Version/i }));
    await user.click(screen.getByRole("button", { name: /^Approve v2$/i }));
    await waitFor(() => {
      expect(approveCalls).toEqual([
        { agentId: agentB.id, versionId: "bb222222-2222-2222-2222-222222222222" },
      ]);
    });
  });

  it("supports Any-Domain Library Inventory draft, blocks invalid CSV, revalidates edited synthetic cases, and builds", async () => {
    const libraryProfile = {
      schema_version: "1.0",
      entity_id_field: "book_id",
      entity_name_field: "title",
      target_label_field: "needs_restock",
      positive_label: "Restock",
      negative_label: "OK",
      input_fields: [
        { name: "book_id", label: "Book ID", field_type: "string", required: true },
        { name: "title", label: "Title", field_type: "string", required: true },
        { name: "available_copies", label: "Available", field_type: "integer", required: true, minimum: 0 },
        { name: "hold_requests", label: "Holds", field_type: "integer", required: true, minimum: 0 },
      ],
      output_fields: [
        { name: "needs_restock", label: "Needs Restock", field_type: "boolean", required: true },
      ],
      parameters: [
        { key: "hold_ratio_threshold", label: "Hold Ratio", param_type: "number", default: 1.5, minimum: 0.5, maximum: 10 },
      ],
      rules: [
        { rule_id: "high_hold", description: "High hold pressure", field: "hold_requests", operator: "gte", compare_param: "hold_ratio_threshold", effect: "flag_positive" },
      ],
      capabilities_plan: [
        { step_id: "schema", order: 1, capability_id: "validate_schema", depends_on: [] },
        { step_id: "report", order: 2, capability_id: "generate_structured_report", depends_on: ["schema"] },
      ],
      unsupported_requirements: ["Live ILS barcode sync"],
      external_integration_disclosure: "No live library database connected.",
      dataset_disclosure: "Synthetic cases only.",
    };

    const draftResp = {
      agent_spec: { ...mockBuilt.agent_spec, agent_name: "Library Inventory Agent", domain: "Library Inventory", spec_mode: "custom_spec", custom_profile: libraryProfile },
      custom_profile: libraryProfile,
      unsupported_requirements: libraryProfile.unsupported_requirements,
      external_integration_disclosure: libraryProfile.external_integration_disclosure,
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Mocked",
    };

    const invalidBundle = {
      source_format: "csv",
      source_type: "user_uploaded",
      schema_version: "1.0",
      raw_payload: "case_id,book_id,title,available_copies,hold_requests,needs_restock\nC1,B1,Bad,abc,2,true",
      total_rows: 1,
      valid_rows: 0,
      invalid_rows: 1,
      columns_detected: ["case_id", "book_id", "title", "available_copies", "hold_requests", "needs_restock"],
      execution_ready: false,
      dataset_fingerprint: "1111111111111111",
      split_counts: { tune: 1, validation: 0 },
      split_strategy: "single_split_insufficient_rows",
      split_disclosure: "Single split only.",
      rows: [
        {
          row_index: 0,
          case_id: "C1",
          valid: false,
          raw_record: { book_id: "B1", title: "=CMD()", available_copies: "abc" },
          normalized_record: { book_id: "B1", title: "=CMD()", available_copies: "abc" },
          display_record: { book_id: "B1", title: "'=CMD()", available_copies: "abc" },
          label: true,
          split: "tune",
          missing_fields: [],
          errors: [{ row_index: 0, case_id: "C1", field: "available_copies", error_type: "type_error", message: "Cannot parse 'abc' as integer." }],
        },
      ],
      errors: [{ row_index: 0, case_id: "C1", field: "available_copies", error_type: "type_error", message: "Cannot parse 'abc' as integer." }],
      disclosure: "User-supplied.",
    };

    const synthInitial = {
      ...invalidBundle,
      source_format: "json",
      source_type: "synthetic_generated",
      total_rows: 2,
      valid_rows: 2,
      invalid_rows: 0,
      execution_ready: true,
      dataset_fingerprint: "aaaa2222bbbb3333",
      split_counts: { tune: 1, validation: 1 },
      split_strategy: "explicit_preserved",
      split_disclosure: "Explicit preserved.",
      errors: [],
      rows: [
        { row_index: 0, case_id: "SYN-1", valid: true, raw_record: { book_id: "B1", title: "Alpha", available_copies: 1, hold_requests: 5 }, normalized_record: { book_id: "B1", title: "Alpha", available_copies: 1, hold_requests: 5 }, display_record: { book_id: "B1", title: "Alpha", available_copies: 1, hold_requests: 5 }, label: true, split: "tune", missing_fields: [], errors: [] },
        { row_index: 1, case_id: "SYN-2", valid: true, raw_record: { book_id: "B2", title: "Beta", available_copies: 5, hold_requests: 0 }, normalized_record: { book_id: "B2", title: "Beta", available_copies: 5, hold_requests: 0 }, display_record: { book_id: "B2", title: "Beta", available_copies: 5, hold_requests: 0 }, label: false, split: "validation", missing_fields: [], errors: [] },
      ],
    };

    const synthRevalidated = {
      ...synthInitial,
      total_rows: 1,
      valid_rows: 1,
      dataset_fingerprint: "cccc4444dddd5555",
      split_counts: { tune: 1, validation: 0 },
      rows: [synthInitial.rows[0]],
    };

    let buildPayload: Record<string, unknown> | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) return new Response(JSON.stringify([]), { status: 200 });
      if (url.endsWith("/custom-agents/draft-spec")) return new Response(JSON.stringify(draftResp), { status: 200 });
      if (url.endsWith("/custom-agents/validate-dataset")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        return new Response(
          JSON.stringify(body.source_type === "synthetic_generated" ? synthRevalidated : invalidBundle),
          { status: 200 }
        );
      }
      if (url.endsWith("/custom-agents/generate-dataset")) return new Response(JSON.stringify(synthInitial), { status: 200 });
      if (url.endsWith("/agents/build") && init?.method === "POST") {
        buildPayload = JSON.parse(String(init.body));
        return new Response(JSON.stringify({ ...mockBuilt, agent_spec: draftResp.agent_spec }), { status: 201 });
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);

    // Default primary tab is Custom / Any Domain
    expect(screen.getByRole("tab", { name: /Create Custom Agent \(Any Domain\)/i })).toHaveAttribute("aria-selected", "true");
    await user.type(screen.getByLabelText(/Custom problem description/i), "Monitor college library book availability and recommend restocking priorities.");
    await user.click(screen.getByRole("button", { name: /Generate Draft Specification/i }));

    await waitFor(() => {
      expect(screen.getByTestId("custom-spec-review")).toBeInTheDocument();
      expect(screen.getByText(/Live ILS barcode sync/i)).toBeInTheDocument();
    });

    // Invalid CSV shows row error, escapes display formula, and keeps Build disabled
    await user.type(screen.getByLabelText(/Raw CSV or JSON dataset/i), "bad csv data");
    await user.click(screen.getByRole("button", { name: /Validate Dataset/i }));
    await waitFor(() => {
      expect(screen.getByText(/Dataset Not Execution-Ready/i)).toBeInTheDocument();
      expect(screen.getByText(/Cannot parse 'abc' as integer/i)).toBeInTheDocument();
      expect(screen.getByText("'=CMD()")).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Build & Save Agent v1/i })).toBeDisabled();

    // Switch to synthetic tab -> BenchmarkDisclosure shown immediately
    await user.click(screen.getByRole("button", { name: /Generate Synthetic Test Cases/i }));
    expect(screen.getByTestId("synthetic-benchmark-disclosure")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Generate Synthetic Drafts/i }));
    await waitFor(() => {
      expect(screen.getByText(/SHA-256: aaaa2222bbbb/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Build & Save Agent v1/i })).toBeEnabled();

    // Removing a case invalidates fingerprint & disables Build until revalidation
    await user.click(screen.getByRole("button", { name: /Remove row 2 \(SYN-2\)/i }));
    expect(screen.getByText(/previous validation and fingerprint have been cleared/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Build & Save Agent v1/i })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: /Revalidate Edited Dataset \(1\)/i }));
    await waitFor(() => {
      expect(screen.getByText(/SHA-256: cccc4444dddd/i)).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /Build & Save Agent v1/i }));
    await waitFor(() => {
      expect(buildPayload).toMatchObject({
        spec_mode: "custom_spec",
        dataset_bundle: { dataset_fingerprint: "cccc4444dddd5555", source_type: "synthetic_generated" },
      });
    });
  });

  it("displays AgentLab split metrics/provenance and Evolution blind_tune_only + overfitting warning + A->B->A guard", async () => {
    const customRun = {
      ...mockRunV1,
      dataset_case_count: 5,
      metrics: {
        ...mockRunV1.metrics,
        spec_mode: "custom_spec",
        dataset_source_type: "user_uploaded",
        dataset_fingerprint: { sha256: "deadbeef1234567890", case_count: 5 },
        external_integration_disclosure: "No live library database connected.",
        split_metrics: {
          has_holdout: true,
          tune_case_count: 3,
          validation_case_count: 2,
          tune: { ...mockRunV1.metrics, precision: 0.5, recall: 1.0, f1_score: 0.667 },
          validation: { ...mockRunV1.metrics, precision: 1.0, recall: 1.0, f1_score: 1.0 },
        },
      },
    };
    const agentA = { ...mockBuilt.agent, id: "11111111-aaaa-1111-aaaa-111111111111", name: "Library Alpha", active_version_id: "va-1" };
    const agentB = { ...mockBuilt.agent, id: "22222222-bbbb-2222-bbbb-222222222222", name: "Library Beta", active_version_id: "vb-1" };
    const customSpec = { ...mockBuilt.agent_spec, spec_mode: "custom_spec", domain: "Library Inventory", custom_profile: { positive_label: "Restock", negative_label: "OK" } };
    const detailA = { ...agentA, versions: [{ ...mockBuilt.version, id: "va-1", agent_id: agentA.id, agent_spec: customSpec, latest_run: customRun }] };
    const detailB = { ...agentB, versions: [{ ...mockBuilt.version, id: "vb-1", agent_id: agentB.id, agent_spec: customSpec, latest_run: customRun }] };

    let resolveLateA: ((res: Response) => void) | null = null;
    localStorage.setItem("d2a_selected_agent_id", agentA.id);

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return Promise.resolve(new Response(JSON.stringify(mockHealth), { status: 200 }));
      if (url.endsWith("/domains")) return Promise.resolve(new Response(JSON.stringify({ domains: mockDomains }), { status: 200 }));
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) return Promise.resolve(new Response(JSON.stringify([agentA, agentB]), { status: 200 }));
      if (url.endsWith(`/agents/${agentA.id}`)) return Promise.resolve(new Response(JSON.stringify(detailA), { status: 200 }));
      if (url.endsWith(`/agents/${agentB.id}`)) return Promise.resolve(new Response(JSON.stringify(detailB), { status: 200 }));
      if (url.endsWith("/runs")) return Promise.resolve(new Response(JSON.stringify([customRun]), { status: 200 }));
      if (url.includes("/traces")) return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      if (url.endsWith(`/agents/${agentA.id}/feedback-events`)) {
        return Promise.resolve(new Response(JSON.stringify([{ id: "fe-a", agent_id: agentA.id, source_version_id: "va-1", generated_version_id: null, feedback_text: "Alpha stale history", diagnosis: { summary: "" }, proposed_changes: {}, created_at: "2026-01-01T00:00:00Z" }]), { status: 200 }));
      }
      if (url.endsWith(`/agents/${agentB.id}/feedback-events`)) return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      if (url.endsWith(`/agents/${agentA.id}/optimize`) && init?.method === "POST") {
        if (!resolveLateA) {
          return new Promise<Response>((resolve) => {
            resolveLateA = resolve;
          });
        }
        return Promise.resolve(new Response(JSON.stringify({
          feedback_event_id: "fb-overfit",
          agent_id: agentA.id,
          source_version_id: "va-1",
          source_version_number: 1,
          generated_version_id: "va-2",
          generated_version_number: 2,
          v1_run_id: "r1",
          v2_run_id: "r2",
          failure_diagnosis: { summary: "Tune FP", false_positive_cases: [], false_negative_cases: [], false_positive_analysis: "", false_negative_analysis: "", failed_criteria_summary: [], missing_evidence_cases: [], root_causes: [], feedback_interpretation: "", recommended_actions: [], trade_offs: [] },
          v1_config: customSpec,
          v2_config: customSpec,
          config_diff: [],
          change_summary: "FRESH_ALPHA_RESULT",
          v1_metrics: customRun.metrics,
          v2_metrics: customRun.metrics,
          metric_deltas: [],
          execution_mode: "deterministic_dev",
          llm_mode_notice: "Mock",
          workflow_steps_executed: [],
          no_change_justified: false,
          optimization_scope: "blind_tune_only",
          split_deltas: {
            tune: [{ metric: "precision", label: "Precision", v1_value: 0.5, v2_value: 1.0, absolute_change: 0.5, percentage_point_change: 50, unit: "%", improved: true, note: "Improved" }],
            validation: [{ metric: "recall", label: "Recall", v1_value: 1.0, v2_value: 0.0, absolute_change: -1.0, percentage_point_change: -100, unit: "%", improved: false, note: "Regressed" }],
          },
          overfitting_warning: true,
          overfitting_detail: "Tune precision improved while held-out validation recall regressed.",
        }), { status: 200 }));
      }
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Agent Lab/i })[0]);
    await waitFor(() => {
      expect(screen.getByTestId("run-provenance-panel")).toBeInTheDocument();
      expect(screen.getByText(/SHA-256: deadbeef1234/i)).toBeInTheDocument();
      expect(screen.getByText(/No live library database connected/i)).toBeInTheDocument();
      expect(screen.getByText(/Run 5-Case Benchmark/i)).toBeInTheDocument();
    });

    // Evolution: verify neutral copy, A->B->A invalidates pending first A request & clears history/feedback
    await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);
    await waitFor(() => {
      expect(screen.getByText(/Alpha stale history/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Load Example Feedback/i })).toBeInTheDocument();
    });

    const fbInput = screen.getByLabelText(/Natural-Language Feedback/i);
    await user.type(fbInput, "First draft feedback");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));

    // Rapid switch A -> B -> A while first request is still pending
    await user.selectOptions(screen.getByLabelText(/^Agent:$/i), agentB.id);
    await waitFor(() => {
      expect(screen.queryByText(/Alpha stale history/i)).not.toBeInTheDocument();
      expect((screen.getByLabelText(/Natural-Language Feedback/i) as HTMLTextAreaElement).value).toBe("");
    });
    await user.selectOptions(screen.getByLabelText(/^Agent:$/i), agentA.id);

    // Resolve obsolete first A request -> MUST be ignored by independent tokens
    // (agentSwitchSeqRef, historySeqRef, optimizeOpSeqRef, approveOpSeqRef)
    resolveLateA!(new Response(JSON.stringify({
      feedback_event_id: "fb-obsolete",
      agent_id: agentA.id,
      source_version_id: "va-1",
      source_version_number: 1,
      generated_version_id: "va-999",
      generated_version_number: 99,
      v1_run_id: "r1",
      v2_run_id: "r9",
      failure_diagnosis: { summary: "", false_positive_cases: [], false_negative_cases: [], false_positive_analysis: "", false_negative_analysis: "", failed_criteria_summary: [], missing_evidence_cases: [], root_causes: [], feedback_interpretation: "", recommended_actions: [], trade_offs: [] },
      v1_config: customSpec,
      v2_config: customSpec,
      config_diff: [],
      change_summary: "OBSOLETE_A_RESULT",
      v1_metrics: customRun.metrics,
      v2_metrics: customRun.metrics,
      metric_deltas: [],
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Mock",
      workflow_steps_executed: [],
      no_change_justified: false,
    }), { status: 200 }));

    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByText("OBSOLETE_A_RESULT")).not.toBeInTheDocument();

    // Now run a fresh optimize on A and verify completion cleanup (button re-enabled after same-agent refresh!) + blind_tune_only + overfitting warning
    await user.type(screen.getByLabelText(/Natural-Language Feedback/i), "Reduce false positives");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByText("FRESH_ALPHA_RESULT")).toBeInTheDocument();
      expect(screen.getByTestId("optimization-scope-badge")).toHaveTextContent("blind_tune_only");
      expect(screen.getByTestId("overfitting-warning-banner")).toBeInTheDocument();
      expect(screen.getByTestId("split-deltas-section")).toBeInTheDocument();
    });
    // Must NOT stay stuck in optimizing=true after refreshSelectedAgent returns new object ref
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Generate & Test V2/i })).toBeEnabled();
    });
  });

  it("closes ConfirmDialog and clears approving state after same-agent refresh in Evolution", async () => {
    const agent = { ...mockBuilt.agent, id: "aaaaaaaa-1111-1111-1111-111111111111", name: "Approve Check Agent", active_version_id: "v1-id" };
    let getAgentCalls = 0;
    const makeDetail = () => {
      getAgentCalls += 1;
      return {
        ...agent,
        versions: [
          { ...mockBuilt.version, id: "v1-id", agent_id: agent.id, agent_spec: mockBuilt.agent_spec, latest_run: mockRunV1, status: "tested" },
          { ...mockBuilt.version, id: "v2-id", version_number: 2, agent_id: agent.id, agent_spec: { ...mockBuilt.agent_spec, version_label: "v2" }, latest_run: mockRunV1, status: getAgentCalls > 2 ? "approved" : "tested" },
        ],
      };
    };
    let listAgentsCalls = 0;
    localStorage.setItem("d2a_selected_agent_id", agent.id);
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) {
        listAgentsCalls += 1;
        return new Response(JSON.stringify([agent]), { status: 200 });
      }
      if (url.endsWith(`/agents/${agent.id}`)) return new Response(JSON.stringify(makeDetail()), { status: 200 });
      if (url.endsWith("/feedback-events")) return new Response(JSON.stringify([]), { status: 200 });
      if (url.endsWith("/optimize") && init?.method === "POST") {
        return new Response(JSON.stringify({
          feedback_event_id: "fb-1",
          agent_id: agent.id,
          source_version_id: "v1-id",
          source_version_number: 1,
          generated_version_id: "v2-id",
          generated_version_number: 2,
          v1_run_id: "r1",
          v2_run_id: "r2",
          failure_diagnosis: { summary: "ok", false_positive_cases: [], false_negative_cases: [], false_positive_analysis: "", false_negative_analysis: "", failed_criteria_summary: [], missing_evidence_cases: [], root_causes: [], feedback_interpretation: "", recommended_actions: [], trade_offs: [] },
          v1_config: mockBuilt.agent_spec,
          v2_config: { ...mockBuilt.agent_spec, version_label: "v2" },
          config_diff: [],
          change_summary: "READY_TO_APPROVE",
          v1_metrics: mockRunV1.metrics,
          v2_metrics: mockRunV1.metrics,
          metric_deltas: [],
          execution_mode: "deterministic_dev",
          llm_mode_notice: "Mock",
          workflow_steps_executed: [],
          no_change_justified: false,
          dataset_compatible: false,
          dataset_compatibility_detail: "Dataset mismatch detected between v1 and v2.",
        }), { status: 200 });
      }
      if (url.endsWith("/approve") && init?.method === "POST") {
        return new Response(JSON.stringify({
          agent_id: agent.id,
          approved_version_id: "v2-id",
          approved_version_number: 2,
          superseded_version_ids: [],
          status: "approved",
          approved_at: "2026-01-01T00:05:00Z",
          message: "Approved v2.",
        }), { status: 200 });
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);
    await waitFor(() => expect(screen.getByText(/Approve Check Agent · Turn real execution failures/i)).toBeInTheDocument());

    const callsBefore = listAgentsCalls;
    await user.type(screen.getByLabelText(/Natural-Language Feedback/i), "Optimize this agent");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByText("READY_TO_APPROVE")).toBeInTheDocument();
      expect(screen.getByTestId("dataset-incompatible-banner")).toBeInTheDocument();
      expect(screen.getByTestId("metric-comparison-suppressed")).toBeInTheDocument();
      expect(
        screen.getByText(
          /Metric comparison and chart are suppressed because V1 and V2 were evaluated on different dataset fingerprints/i
        )
      ).toBeInTheDocument();
      expect(screen.queryByText("Genuine Metric Comparison")).not.toBeInTheDocument();
      expect(screen.queryByText(/v1 vs v2 Chart \(%\)/i)).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Generate & Test V2/i })).toBeEnabled();
    });
    expect(listAgentsCalls).toBeGreaterThan(callsBefore);

    await user.click(screen.getByRole("button", { name: /Approve V2 as Active Version/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^Approve v2$/i }));

    // ConfirmDialog MUST actually close after same-agent refreshSelectedAgent resolves!
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
  });

  it("renders comparison normally for dataset_compatible=true and preserves unverified notice for null", async () => {
    const agent = { ...mockBuilt.agent, id: "cccccccc-2222-2222-2222-222222222222", name: "Compat Check Agent", active_version_id: "v1-id" };
    const detail = {
      ...agent,
      versions: [
        { ...mockBuilt.version, id: "v1-id", agent_id: agent.id, agent_spec: mockBuilt.agent_spec, latest_run: mockRunV1, status: "tested" },
      ],
    };
    const makeOpt = (compat: boolean | null, detailText: string | null) => ({
      feedback_event_id: "fb-c",
      agent_id: agent.id,
      source_version_id: "v1-id",
      source_version_number: 1,
      generated_version_id: "v2-id",
      generated_version_number: 2,
      v1_run_id: "r1",
      v2_run_id: "r2",
      failure_diagnosis: { summary: "ok", false_positive_cases: [], false_negative_cases: [], false_positive_analysis: "", false_negative_analysis: "", failed_criteria_summary: [], missing_evidence_cases: [], root_causes: [], feedback_interpretation: "", recommended_actions: [], trade_offs: [] },
      v1_config: mockBuilt.agent_spec,
      v2_config: { ...mockBuilt.agent_spec, version_label: "v2" },
      config_diff: [],
      change_summary: "COMPAT_SUMMARY",
      v1_metrics: mockRunV1.metrics,
      v2_metrics: { ...mockRunV1.metrics, precision: 0.9 },
      metric_deltas: [{ metric: "precision", label: "Precision", v1_value: 0.6, v2_value: 0.9, absolute_change: 0.3, percentage_point_change: 30, unit: "%", improved: true, note: "Improved" }],
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Mock",
      workflow_steps_executed: [],
      no_change_justified: false,
      dataset_compatible: compat,
      dataset_compatibility_detail: detailText,
    });

    let optCall = 0;
    localStorage.setItem("d2a_selected_agent_id", agent.id);
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) return new Response(JSON.stringify([agent]), { status: 200 });
      if (url.endsWith(`/agents/${agent.id}`)) return new Response(JSON.stringify(detail), { status: 200 });
      if (url.endsWith("/feedback-events")) return new Response(JSON.stringify([]), { status: 200 });
      if (url.endsWith("/optimize") && init?.method === "POST") {
        optCall += 1;
        return new Response(
          JSON.stringify(
            optCall === 1
              ? makeOpt(true, "Verified same-dataset comparison.")
              : makeOpt(null, "Dataset compatibility could not be verified because one or both runs lack a canonical SHA-256 dataset fingerprint.")
          ),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);
    await waitFor(() => expect(screen.getByText(/Compat Check Agent · Turn real execution failures/i)).toBeInTheDocument());

    await user.type(screen.getByLabelText(/Natural-Language Feedback/i), "Check compatibility true");
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByText("Genuine Metric Comparison")).toBeInTheDocument();
      expect(screen.getByText(/v1 vs v2 Chart \(%\)/i)).toBeInTheDocument();
      expect(screen.getByText("+30.0 pp")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("dataset-incompatible-banner")).not.toBeInTheDocument();
    expect(screen.queryByTestId("metric-comparison-suppressed")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dataset-compat-unverified")).not.toBeInTheDocument();

    // Legacy null compatibility: unverified notice shown, normal comparison preserved
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));
    await waitFor(() => {
      expect(screen.getByTestId("dataset-compat-unverified")).toBeInTheDocument();
      expect(screen.getByText(/Dataset compatibility could not be verified/i)).toBeInTheDocument();
      expect(screen.getByText("Genuine Metric Comparison")).toBeInTheDocument();
      expect(screen.getByText(/v1 vs v2 Chart \(%\)/i)).toBeInTheDocument();
    });
    expect(screen.queryByTestId("metric-comparison-suppressed")).not.toBeInTheDocument();
  });

  it("ignores stale dataset validation responses, removes duplicate case_id by row identity preserving order, and clears Builder result on tab switch both directions", async () => {
    const profile = {
      schema_version: "1.0",
      entity_id_field: "book_id",
      entity_name_field: "title",
      target_label_field: "needs_restock",
      positive_label: "Restock",
      negative_label: "OK",
      input_fields: [
        { name: "book_id", label: "Book ID", field_type: "string", required: true },
        { name: "title", label: "Title", field_type: "string", required: true },
      ],
      output_fields: [{ name: "needs_restock", label: "Needs Restock", field_type: "boolean", required: true }],
      parameters: [],
      rules: [],
      capabilities_plan: [{ step_id: "schema", order: 1, capability_id: "validate_schema", depends_on: [] }],
      unsupported_requirements: [],
      external_integration_disclosure: "",
      dataset_disclosure: "",
    };
    const draftResp = {
      agent_spec: { ...mockBuilt.agent_spec, spec_mode: "custom_spec", custom_profile: profile },
      custom_profile: profile,
      unsupported_requirements: [],
      external_integration_disclosure: "",
      execution_mode: "deterministic_dev",
      llm_mode_notice: "Mock",
    };

    let resolveStaleVal: ((r: Response) => void) | null = null;
    const dupSynth = {
      source_format: "json",
      source_type: "synthetic_generated",
      schema_version: "1.0",
      raw_payload: "[]",
      total_rows: 3,
      valid_rows: 3,
      invalid_rows: 0,
      columns_detected: ["case_id", "book_id", "title"],
      execution_ready: true,
      dataset_fingerprint: "dup111111111",
      split_counts: { tune: 3, validation: 0 },
      split_strategy: "single_split_insufficient_rows",
      split_disclosure: "Only 3 rows.",
      errors: [],
      disclosure: "Synthetic.",
      rows: [
        { row_index: 0, case_id: "DUP-1", valid: true, raw_record: { book_id: "B1", title: "First Keep" }, normalized_record: { book_id: "B1", title: "First Keep" }, display_record: { book_id: "B1", title: "First Keep" }, label: true, split: "tune", missing_fields: [], errors: [] },
        { row_index: 1, case_id: "DUP-1", valid: true, raw_record: { book_id: "B2", title: "Middle Remove" }, normalized_record: { book_id: "B2", title: "Middle Remove" }, display_record: { book_id: "B2", title: "Middle Remove" }, label: false, split: "validation", missing_fields: [], errors: [] },
        { row_index: 2, case_id: "KEEP-2", valid: true, raw_record: { book_id: "B3", title: "Last Keep" }, normalized_record: { book_id: "B3", title: "Last Keep" }, display_record: { book_id: "B3", title: "Last Keep" }, label: true, split: "tune", missing_fields: [], errors: [] },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) return Promise.resolve(new Response(JSON.stringify(mockHealth), { status: 200 }));
      if (url.endsWith("/domains")) return Promise.resolve(new Response(JSON.stringify({ domains: mockDomains }), { status: 200 }));
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      if (url.endsWith("/custom-agents/draft-spec")) return Promise.resolve(new Response(JSON.stringify(draftResp), { status: 200 }));
      if (url.endsWith("/custom-agents/validate-dataset")) {
        if (!resolveStaleVal) {
          return new Promise<Response>((resolve) => {
            resolveStaleVal = resolve;
          });
        }
        return Promise.resolve(new Response(JSON.stringify(dupSynth), { status: 200 }));
      }
      if (url.endsWith("/custom-agents/generate-dataset")) return Promise.resolve(new Response(JSON.stringify(dupSynth), { status: 200 }));
      if (url.endsWith("/agents/build") && init?.method === "POST") {
        return Promise.resolve(new Response(JSON.stringify(mockBuilt), { status: 201 }));
      }
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    });

    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText(/Custom problem description/i), "Monitor library inventory and duplicate case ids.");
    await user.click(screen.getByRole("button", { name: /Generate Draft Specification/i }));
    await waitFor(() => expect(screen.getByTestId("dataset-source-panel")).toBeInTheDocument());

    // Start CSV validation, edit textarea mid-flight, then resolve stale response -> MUST be ignored!
    const ta = screen.getByLabelText(/Raw CSV or JSON dataset/i);
    await user.type(ta, "row1");
    await user.click(screen.getByRole("button", { name: /Validate Dataset/i }));
    await user.type(ta, " edited");

    resolveStaleVal!(new Response(JSON.stringify({ ...dupSynth, dataset_fingerprint: "stale9999999" }), { status: 200 }));
    await new Promise((r) => setTimeout(r, 40));
    expect(screen.queryByText(/stale9999999/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Build & Save Agent v1/i })).toBeDisabled();

    // Duplicate case_id removal removes ONLY the clicked row (row 2) and preserves order & surviving duplicate!
    await user.click(screen.getByRole("button", { name: /Generate Synthetic Test Cases/i }));
    await user.click(screen.getByRole("button", { name: /Generate Synthetic Drafts/i }));
    await waitFor(() => expect(screen.getByText(/SHA-256: dup111111111/i)).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Remove row 2 \(DUP-1\)/i }));
    expect(screen.getByRole("button", { name: /Revalidate Edited Dataset \(2\)/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Build & Save Agent v1/i })).toBeDisabled();
    expect(screen.getByText(/previous validation and fingerprint have been cleared/i)).toBeInTheDocument();

    // Assert exact surviving rows and order: DUP-1 (true, tune) followed by KEEP-2 (true, tune); removed row (false, validation) gone
    const tbodyRows = screen.getByTestId("dataset-source-panel").querySelectorAll("tbody tr");
    expect(tbodyRows).toHaveLength(2);
    expect(tbodyRows[0]).toHaveTextContent("DUP-1");
    expect(tbodyRows[0]).toHaveTextContent("true");
    expect(tbodyRows[0]).toHaveTextContent("tune");
    expect(tbodyRows[1]).toHaveTextContent("KEEP-2");
    expect(tbodyRows[1]).toHaveTextContent("true");
    expect(tbodyRows[1]).toHaveTextContent("tune");
    expect(screen.queryByText("validation")).not.toBeInTheDocument();

    // Revalidate and build custom agent so custom result banner is visible, then test custom -> registered clearing
    await user.click(screen.getByRole("button", { name: /Revalidate Edited Dataset \(2\)/i }));
    await waitFor(() => expect(screen.getByText(/SHA-256: dup111111111/i)).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Build & Save Agent v1/i }));
    await waitFor(() => expect(screen.getByText("Core Analytical Tools Executed")).toBeInTheDocument());

    await user.click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));
    expect(screen.queryByText("Core Analytical Tools Executed")).not.toBeInTheDocument();

    // Test registered -> custom clearing while preserving custom problem description
    await waitFor(() => expect(screen.getByRole("radio", { name: /Cold Chain Monitoring/i })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Load Cold Chain Monitoring Demo Prompt/i }));
    await user.click(screen.getByRole("button", { name: /^Build Agent$/i }));
    await waitFor(() => expect(screen.getByText("Core Analytical Tools Executed")).toBeInTheDocument());

    await user.click(screen.getByRole("tab", { name: /Create Custom Agent \(Any Domain\)/i }));
    expect(screen.queryByText("Core Analytical Tools Executed")).not.toBeInTheDocument();
    expect((screen.getByLabelText(/Custom problem description/i) as HTMLTextAreaElement).value).toContain("Monitor library inventory");
  });

  it("hides registered empty-state box on Custom tab and shows it on Registered tab", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("tab", { name: /Create Custom Agent \(Any Domain\)/i })).toHaveAttribute(
        "aria-selected",
        "true"
      )
    );
    expect(screen.queryByText("No compiled specification yet")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: /Registered Reference Domains/i }));
    expect(screen.getByText("No compiled specification yet")).toBeInTheDocument();
  });

  it("hydrates Evolution comparison on initial load for matching fingerprints and suppresses chart for false/null", async () => {
    const baseAgent = {
      ...mockBuilt.agent,
      id: "dddddddd-1111-1111-1111-111111111111",
      name: "Hydration Test Agent",
      active_version_id: "h-v1",
    };
    const makeRun = (id: string, sha: string | null, prec: number) => ({
      ...mockRunV1,
      id,
      metrics: {
        ...mockRunV1.metrics,
        precision: prec,
        recall: 1.0,
        f1_score: Number(((2 * prec) / (prec + 1)).toFixed(4)),
        dataset_fingerprint: sha ? { sha256: sha, case_count: 10 } : undefined,
        split_metrics: {
          has_holdout: true,
          tune_case_count: 6,
          validation_case_count: 4,
          tune: { ...mockRunV1.metrics, precision: prec, recall: 1.0, f1_score: prec },
          validation: { ...mockRunV1.metrics, precision: prec, recall: 1.0, f1_score: prec },
        },
      },
    });
    const makeEvent = (agentId: string) => [
      {
        id: "fe-hyd-1",
        agent_id: agentId,
        source_version_id: "h-v1",
        generated_version_id: "h-v2",
        feedback_text: "Evaluate audit threshold",
        diagnosis: {
          summary: "Hydrated diagnosis summary.",
          false_positive_cases: [],
          false_negative_cases: [],
          false_positive_analysis: "",
          false_negative_analysis: "",
          failed_criteria_summary: [],
          missing_evidence_cases: [],
          root_causes: ["No tune errors"],
          feedback_interpretation: "",
          recommended_actions: [],
          trade_offs: [],
        },
        proposed_changes: {
          change_summary: "HYDRATED_SUMMARY_TEXT",
          config_diff: [],
          no_change_justified: true,
          optimization_scope: "blind_tune_only",
        },
        created_at: "2026-12-20T00:00:00Z",
      },
    ];

    const scenarios: Array<{ label: string; fp1: string | null; fp2: string | null }> = [
      { label: "match", fp1: "aaa111bbb222", fp2: "aaa111bbb222" },
      { label: "mismatch", fp1: "aaa111bbb222", fp2: "ccc333ddd444" },
      { label: "missing", fp1: null, fp2: null },
    ];

    for (const sc of scenarios) {
      vi.restoreAllMocks();
      const agent = { ...baseAgent, id: `dddddddd-1111-1111-1111-${sc.label === "match" ? "000000000001" : sc.label === "mismatch" ? "000000000002" : "000000000003"}` };
      const detail = {
        ...agent,
        versions: [
          { ...mockBuilt.version, id: "h-v1", version_number: 1, agent_id: agent.id, agent_spec: mockBuilt.agent_spec, latest_run: makeRun("r-h1", sc.fp1, 0.8), status: "tested" },
          { ...mockBuilt.version, id: "h-v2", version_number: 2, agent_id: agent.id, agent_spec: { ...mockBuilt.agent_spec, version_label: "v2" }, latest_run: makeRun("r-h2", sc.fp2, 1.0), status: "tested" },
        ],
      };
      localStorage.setItem("d2a_selected_agent_id", agent.id);
      vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
        const url = String(input);
        if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
        if (url.endsWith("/domains")) return new Response(JSON.stringify({ domains: mockDomains }), { status: 200 });
        if (url.endsWith("/agents")) return new Response(JSON.stringify([agent]), { status: 200 });
        if (url.endsWith(`/agents/${agent.id}`)) return new Response(JSON.stringify(detail), { status: 200 });
        if (url.endsWith("/feedback-events")) return new Response(JSON.stringify(makeEvent(agent.id)), { status: 200 });
        return new Response(JSON.stringify([]), { status: 200 });
      });

      const { unmount } = render(<App />);
      const user = userEvent.setup();
      await user.click(screen.getAllByRole("link", { name: /Evolution/i })[0]);
      await waitFor(() => {
        expect(screen.getByRole("heading", { name: /v1 → v2 Comparison/i })).toBeInTheDocument();
        expect(screen.getAllByText("HYDRATED_SUMMARY_TEXT").length).toBeGreaterThanOrEqual(1);
        expect(screen.getByTestId("optimization-scope-badge")).toHaveTextContent("blind_tune_only");
      });

      if (sc.label === "match") {
        expect(screen.getByText("Genuine Metric Comparison")).toBeInTheDocument();
        expect(screen.getByText(/v1 vs v2 Chart \(%\)/i)).toBeInTheDocument();
        expect(screen.queryByTestId("metric-comparison-suppressed")).not.toBeInTheDocument();
        expect(screen.queryByTestId("dataset-incompatible-banner")).not.toBeInTheDocument();
      } else if (sc.label === "mismatch") {
        expect(screen.getByTestId("dataset-incompatible-banner")).toBeInTheDocument();
        expect(screen.getByTestId("metric-comparison-suppressed")).toBeInTheDocument();
        expect(screen.queryByText("Genuine Metric Comparison")).not.toBeInTheDocument();
        expect(screen.queryByText(/v1 vs v2 Chart \(%\)/i)).not.toBeInTheDocument();
      } else {
        expect(screen.getByTestId("dataset-compat-unverified")).toBeInTheDocument();
        expect(screen.getByTestId("metric-comparison-suppressed")).toBeInTheDocument();
        expect(screen.queryByText("Genuine Metric Comparison")).not.toBeInTheDocument();
        expect(screen.queryByText(/v1 vs v2 Chart \(%\)/i)).not.toBeInTheDocument();
      }
      unmount();
    }
  });
});
