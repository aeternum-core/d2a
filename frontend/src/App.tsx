import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppProvider } from "./context/AppContext";
import { Layout } from "./components/Layout";
import { BuilderPage } from "./pages/BuilderPage";
import { AgentLabPage } from "./pages/AgentLabPage";
import { EvolutionPage } from "./pages/EvolutionPage";

export function App() {
  return (
    <AppProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Layout />}>
            <Route index element={<Navigate to="/builder" replace />} />
            <Route path="builder" element={<BuilderPage />} />
            <Route path="agent-lab" element={<AgentLabPage />} />
            <Route path="evolution" element={<EvolutionPage />} />
            <Route path="*" element={<Navigate to="/builder" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProvider>
  );
}

export default App;
