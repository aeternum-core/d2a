import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { api } from "../lib/api";
import type { AgentDetail, AgentSummary, DomainSummary, HealthStatus } from "../types/api";

export interface ToastMessage {
  id: string;
  type: "success" | "error" | "info";
  title: string;
  description?: string;
}

interface AppContextValue {
  health: HealthStatus | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
  domains: DomainSummary[];
  domainsLoading: boolean;
  domainsError: string | null;
  refreshDomains: () => Promise<DomainSummary[]>;
  selectedDomainId: string | null;
  setSelectedDomainId: (id: string | null) => void;
  selectedDomain: DomainSummary | null;
  agents: AgentSummary[];
  agentsLoading: boolean;
  agentsError: string | null;
  refreshAgents: () => Promise<AgentSummary[]>;
  selectedAgentId: string | null;
  setSelectedAgentId: (id: string | null) => void;
  selectedAgent: AgentDetail | null;
  selectedAgentLoading: boolean;
  refreshSelectedAgent: (agentIdOverride?: string) => Promise<AgentDetail | null>;
  toasts: ToastMessage[];
  pushToast: (toast: Omit<ToastMessage, "id">) => void;
  dismissToast: (id: string) => void;
}

const STORAGE_KEY = "d2a_selected_agent_id";
const DOMAIN_STORAGE_KEY = "d2a_selected_domain_id";

function sanitizeDomainList(raw: unknown): DomainSummary[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter((item): item is DomainSummary => {
    if (!item || typeof item !== "object") return false;
    const d = item as Partial<DomainSummary>;
    return (
      typeof d.id === "string" &&
      d.id.trim().length > 0 &&
      typeof d.name === "string" &&
      d.name.trim().length > 0 &&
      typeof d.description === "string" &&
      Array.isArray(d.capabilities) &&
      Array.isArray(d.tools)
    );
  });
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [domains, setDomains] = useState<DomainSummary[]>([]);
  const [domainsLoading, setDomainsLoading] = useState(true);
  const [domainsError, setDomainsError] = useState<string | null>(null);
  const [selectedDomainId, setSelectedDomainIdState] = useState<string | null>(() => {
    try {
      return localStorage.getItem(DOMAIN_STORAGE_KEY);
    } catch {
      return null;
    }
  });

  const [agents, setAgents] = useState<AgentSummary[]>([]);
  const [agentsLoading, setAgentsLoading] = useState(false);
  const [agentsError, setAgentsError] = useState<string | null>(null);

  const [selectedAgentId, setSelectedAgentIdState] = useState<string | null>(() => {
    try {
      return localStorage.getItem(STORAGE_KEY);
    } catch {
      return null;
    }
  });
  const [selectedAgent, setSelectedAgent] = useState<AgentDetail | null>(null);
  const [selectedAgentLoading, setSelectedAgentLoading] = useState(false);

  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (toast: Omit<ToastMessage, "id">) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { ...toast, id }]);
      setTimeout(() => dismissToast(id), 5000);
    },
    [dismissToast]
  );

  const setSelectedAgentId = useCallback((id: string | null) => {
    setSelectedAgentIdState(id);
    try {
      if (id) localStorage.setItem(STORAGE_KEY, id);
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
  }, []);

  const setSelectedDomainId = useCallback((id: string | null) => {
    setSelectedDomainIdState(id);
    try {
      if (id) localStorage.setItem(DOMAIN_STORAGE_KEY, id);
      else localStorage.removeItem(DOMAIN_STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const data = await api.getHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Backend unreachable");
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshDomains = useCallback(async (): Promise<DomainSummary[]> => {
    setDomainsLoading(true);
    try {
      const res = await api.listDomains();
      const valid = sanitizeDomainList(res?.domains);
      setDomains(valid);
      setDomainsError(null);
      setSelectedDomainIdState((prev) => {
        if (prev && valid.some((d) => d.id === prev)) return prev;
        const first = valid[0]?.id ?? null;
        try {
          if (first) localStorage.setItem(DOMAIN_STORAGE_KEY, first);
          else localStorage.removeItem(DOMAIN_STORAGE_KEY);
        } catch {
          // ignore
        }
        return first;
      });
      return valid;
    } catch (err) {
      setDomains([]);
      setSelectedDomainIdState(null);
      setDomainsError(err instanceof Error ? err.message : "Failed to load registered domains.");
      return [];
    } finally {
      setDomainsLoading(false);
    }
  }, []);

  const refreshAgents = useCallback(async (): Promise<AgentSummary[]> => {
    setAgentsLoading(true);
    try {
      const list = await api.listAgents();
      setAgents(list);
      setAgentsError(null);
      setSelectedAgentIdState((prev) => {
        if (prev && list.some((a) => a.id === prev)) return prev;
        const first = list[0]?.id ?? null;
        try {
          if (first) localStorage.setItem(STORAGE_KEY, first);
        } catch {
          // ignore
        }
        return first;
      });
      return list;
    } catch (err) {
      setAgentsError(err instanceof Error ? err.message : "Failed to load agents");
      return [];
    } finally {
      setAgentsLoading(false);
    }
  }, []);

  const refreshSelectedAgent = useCallback(
    async (agentIdOverride?: string): Promise<AgentDetail | null> => {
      const targetId = agentIdOverride ?? selectedAgentId;
      if (!targetId) {
        setSelectedAgent(null);
        return null;
      }
      setSelectedAgentLoading(true);
      try {
        const detail = await api.getAgent(targetId);
        setSelectedAgent(detail);
        return detail;
      } catch {
        setSelectedAgent(null);
        return null;
      } finally {
        setSelectedAgentLoading(false);
      }
    },
    [selectedAgentId]
  );

  useEffect(() => {
    void refreshHealth();
    void refreshDomains();
    void refreshAgents();
  }, [refreshHealth, refreshDomains, refreshAgents]);

  useEffect(() => {
    if (selectedAgentId) {
      void refreshSelectedAgent(selectedAgentId);
    } else {
      setSelectedAgent(null);
    }
  }, [selectedAgentId, refreshSelectedAgent]);

  const selectedDomain =
    selectedDomainId ? domains.find((d) => d.id === selectedDomainId) ?? null : null;

  return (
    <AppContext.Provider
      value={{
        health,
        healthLoading,
        healthError,
        refreshHealth,
        domains,
        domainsLoading,
        domainsError,
        refreshDomains,
        selectedDomainId,
        setSelectedDomainId,
        selectedDomain,
        agents,
        agentsLoading,
        agentsError,
        refreshAgents,
        selectedAgentId,
        setSelectedAgentId,
        selectedAgent,
        selectedAgentLoading,
        refreshSelectedAgent,
        toasts,
        pushToast,
        dismissToast,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
