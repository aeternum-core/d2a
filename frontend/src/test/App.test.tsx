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

    // 5. Optimize Agent B and verify Beta's comparison works and approves cleanly under Agent B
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
});
