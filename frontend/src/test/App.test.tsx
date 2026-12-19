import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { formatCurrencyINR, formatLatency, formatPercent } from "../lib/api";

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
  dataset: { loaded: true, dataset_name: "urban_waterlogging_synthetic_v1", case_count: 12 },
  tools_registered: 5,
  synthetic_disclosure:
    "Benchmark uses a 12-case synthetic engineering dataset for prototype validation.",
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
      heavy_rainfall_mm_hr: 35,
      extreme_rainfall_mm_hr: 60,
      long_duration_hr: 2,
      low_slope_percent: 1.5,
      depression_depth_cm: 15,
      high_blockage_ratio: 0.4,
      bottleneck_dcr_threshold: 0.75,
      critical_dcr_threshold: 1.2,
      require_drainage_connectivity: false,
      rainfall_alone_can_trigger: true,
      require_missing_data_flag: true,
      require_evidence_count: 2,
      require_elevation_confirmation: false,
      min_confidence_for_positive: 0.25,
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

describe("D2A Frontend Workflows", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("loads demo prompt only on click and builds agent v1 via API", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
      if (url.endsWith("/agents") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/agents/build") && init?.method === "POST") {
        return new Response(JSON.stringify(mockBuilt), { status: 201 });
      }
      if (url.includes(`/agents/${mockBuilt.agent.id}`)) {
        return new Response(
          JSON.stringify({ ...mockBuilt.agent, versions: [{ ...mockBuilt.version, agent_spec: mockBuilt.agent_spec, domain_understanding: mockBuilt.domain_understanding, evaluation_criteria: mockBuilt.evaluation_criteria, latest_run: null }] }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);

    // Persistent disclosure visible
    expect(
      screen.getByText(/12-case synthetic engineering dataset/i)
    ).toBeInTheDocument();

    // Demo prompt button populates textarea without auto-building
    await user.click(screen.getByRole("button", { name: /Load Urban Waterlogging Demo Prompt/i }));
    const textarea = screen.getByLabelText(/Natural-Language Domain Problem/i) as HTMLTextAreaElement;
    expect(textarea.value).toContain("recurring waterlogging");
    expect(fetchMock).not.toHaveBeenCalledWith(
      expect.stringContaining("/agents/build"),
      expect.anything()
    );

    // Click Build Agent -> renders compiled AgentSpec and criteria
    await user.click(screen.getByRole("button", { name: /Build Agent/i }));
    await waitFor(() => {
      expect(screen.getByText("Core Analytical Tools Executed")).toBeInTheDocument();
    });
    expect(screen.getByText(/Open in Agent Lab/i)).toBeInTheDocument();
  });

  it("displays clear API error state when build fails", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify(mockHealth), { status: 200 });
      }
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

    await user.click(screen.getByRole("button", { name: /Load Urban Waterlogging Demo Prompt/i }));
    await user.click(screen.getByRole("button", { name: /Build Agent/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/DATABASE_URL is not configured/i);
    });
  });

  it("runs benchmark in Agent Lab and renders genuine metrics & traces", async () => {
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
    const mockTrace = {
      id: "t1",
      run_id: mockRunV1.id,
      case_id: "WL-007",
      location_id: "LOC-IND-07",
      ground_truth: false,
      predicted_label: true,
      outcome: "FP",
      input_summary: { location_name: "Indiranagar Ridge Road" },
      tools_invoked: ["analyze_rainfall_data", "check_culvert_capacity"],
      tool_outputs: {
        analyze_rainfall_data: { rainfall_stress_level: "extreme" },
        check_culvert_capacity: { demand_to_capacity_ratio: 0.48, drainage_connected: true },
        identify_waterlogging_bottlenecks: { triggered_rules: ["rainfall_stress_trigger"] },
      },
      evidence_report: {
        summary: "Indiranagar Ridge Road: POTENTIAL BOTTLENECK.",
        evidence_references: [{ ref_id: "RAIN-1", source_tool: "analyze_rainfall_data", statement: "62 mm/hr" }],
        alternative_hypotheses: ["Curb inlet leaf litter."],
        missing_data_flags: [],
      },
      missing_data_flags: [],
      criterion_results: [{ name: "Core Tools", criterion_type: "tool_used", required: true, weight: 1, passed: true, applicable: true, score: 1, reason: "OK" }],
      all_criteria_passed: true,
      has_missing_evidence: false,
      unsupported_claims_count: 0,
      latency_ms: 3.2,
      error_message: null,
      created_at: "2026-01-01T00:00:01Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (url.endsWith("/agents")) return new Response(JSON.stringify([mockBuilt.agent]), { status: 200 });
      if (url.endsWith(`/agents/${mockBuilt.agent.id}`)) return new Response(JSON.stringify(agentDetail), { status: 200 });
      if (url.endsWith("/runs")) return new Response(JSON.stringify([mockRunV1]), { status: 200 });
      if (url.includes("/traces")) return new Response(JSON.stringify([mockTrace]), { status: 200 });
      return new Response(JSON.stringify([]), { status: 200 });
    });

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getAllByRole("link", { name: /Agent Lab/i })[0]);

    await waitFor(() => {
      expect(screen.getByText("60.0%")).toBeInTheDocument();
    });
    expect(screen.getByText("Indiranagar Ridge Road")).toBeInTheDocument();
    expect(screen.getByText("₹0.00")).toBeInTheDocument();
  });

  it("submits optimization feedback, displays v1 vs v2 diff, and approves v2 with confirmation", async () => {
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

    await user.click(screen.getByRole("button", { name: /Load Precision Feedback Example/i }));
    await user.click(screen.getByRole("button", { name: /Generate & Test V2/i }));

    await waitFor(() => {
      expect(screen.getByText(/thresholds\.bottleneck_dcr_threshold/i)).toBeInTheDocument();
    });
    expect(screen.getByText("+40.0 pp")).toBeInTheDocument();

    // Approve with confirmation dialog
    await user.click(screen.getByRole("button", { name: /Approve V2 as Active Version/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^Approve v2$/i }));

    await waitFor(() => {
      expect(approveSpy).toHaveBeenCalledTimes(1);
    });
  });
});
