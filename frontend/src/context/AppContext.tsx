import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { api } from "../lib/api";
import type { AgentDetail, AgentSummary, HealthStatus } from "../types/api";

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

const AppContext = createContext<AppContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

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
    void refreshAgents();
  }, [refreshHealth, refreshAgents]);

  useEffect(() => {
    if (selectedAgentId) {
      void refreshSelectedAgent(selectedAgentId);
    } else {
      setSelectedAgent(null);
    }
  }, [selectedAgentId, refreshSelectedAgent]);

  return (
    <AppContext.Provider
      value={{
        health,
        healthLoading,
        healthError,
        refreshHealth,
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
