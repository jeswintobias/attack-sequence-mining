import { useEffect, useState } from "react";
import { Header, TABS, type TabId } from "./components/Header";
import { ModelStrip } from "./components/ModelStrip";
import { Brand } from "./components/Brand";
import { PredictView } from "./views/PredictView";
import { ExploreView } from "./views/ExploreView";
import { AuthView } from "./views/AuthView";
import { AuthProvider, useAuth } from "./lib/auth";
import { navigate, usePath } from "./lib/router";
import { readDraft, writeDraft } from "./lib/session";
import type { Account } from "./lib/types";

const AUTH_PATHS = ["/sign-in", "/create-account"];

export default function App() {
  return (
    <AuthProvider>
      <Shell />
    </AuthProvider>
  );
}

/**
 * Signed out, every address shows the sign-in page; signed in, the sign-in
 * addresses forward to the workspace. The API enforces the same rule on its
 * own, so this is the interface following the server, not guarding it.
 */
function Shell() {
  const { state } = useAuth();
  const path = usePath();
  const onAuthPage = AUTH_PATHS.includes(path);

  useEffect(() => {
    if (state.status === "signed-out" && !onAuthPage) navigate("/sign-in", { replace: true });
    if (state.status === "signed-in" && onAuthPage) navigate("/", { replace: true });
  }, [state.status, onAuthPage]);

  if (state.status === "loading") {
    return (
      <div role="status" className="grid min-h-dvh place-items-center bg-plane">
        <div className="flex flex-col items-center gap-3 opacity-80">
          <Brand />
          <span className="sr-only">Loading AttackCast</span>
        </div>
      </div>
    );
  }
  if (state.status === "signed-out") {
    return (
      <AuthView mode={path === "/create-account" ? "create" : "sign-in"} reason={state.reason} />
    );
  }
  return <Workspace account={state.account} />;
}

const isTab = (value: unknown): value is TabId => TABS.some((tab) => tab.id === value);

function Workspace({ account }: { account: Account }) {
  const [tab, setTab] = useState<TabId>(() => readDraft("tab", isTab) ?? "predict");
  useEffect(() => writeDraft("tab", tab), [tab]);
  useEffect(() => {
    document.title = "AttackCast";
  }, []);

  return (
    <div className="min-h-dvh bg-plane">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-30 focus:rounded-md focus:bg-accent focus:px-3 focus:py-2 focus:text-[13px] focus:text-accent-ink"
      >
        Skip to content
      </a>
      <Header active={tab} onChange={setTab} account={account} />
      <ModelStrip />
      <main id="main" className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {TABS.map((entry) => (
          <div
            key={entry.id}
            role="tabpanel"
            id={`panel-${entry.id}`}
            aria-labelledby={`tab-${entry.id}`}
            hidden={entry.id !== tab}
          >
            {entry.id === tab &&
              (entry.id === "predict" ? <PredictView /> : <ExploreView />)}
          </div>
        ))}
      </main>
      <footer className="mx-auto max-w-6xl px-4 pb-8 text-[12px] leading-relaxed text-ink-muted sm:px-6">
        AttackCast forecasts from historical incident reports. Use at your own
        discretion.
      </footer>
    </div>
  );
}
