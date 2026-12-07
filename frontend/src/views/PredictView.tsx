import { navigate, usePath } from "../lib/router";
import { useEffect, useState } from "react";
import { Compass, RotateCcw } from "lucide-react";
import { api } from "../lib/api";
import { readDraft, writeDraft } from "../lib/session";
import { useAsync } from "../lib/useAsync";
import type { PredictResponse, ReconstructResponse, StageResponse } from "../lib/types";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { EmptyState, ErrorState, LoadingState } from "../components/states/States";
import { Skeleton } from "../components/ui/Skeleton";
import { TechniquePicker } from "../components/predict/TechniquePicker";
import { CandidateList } from "../components/predict/CandidateList";
import { KillChainStepper } from "../components/predict/KillChainStepper";
import { ContextPanel } from "../components/predict/ContextPanel";
import { PathReconstruction } from "../components/predict/PathReconstruction";
import { SubmitObservations } from "../components/predict/SubmitObservations";
import { Caveats } from "../components/predict/Caveats";
import { ResponsePlanPanel } from "../components/predict/ResponsePlan";

/**
 * A worked example is loaded on first visit so the application demonstrates
 * itself without anyone having to type an ATT&CK identifier from memory.
 * Valid Accounts followed by Command and Scripting Interpreter is a realistic
 * opening pair and has enough training support to exercise the learned model
 * rather than the fallback.
 */
const WORKED_EXAMPLE = ["T1078", "T1059"];

const isTechniqueList = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === "string");

const sections = [
  { path: "/", label: "What’s Next" },
  { path: "/forecast/response", label: "Get Ahead" },
  { path: "/forecast/path", label: "Trace the Path" },
] as const;

export function PredictView() {
  const path = usePath();
  const section = sections.find((item) => item.path === path) ?? sections[0];
  // Restored after a session expiry, so an investigation is not lost to a re-sign-in.
  const [observed, setObserved] = useState<string[]>(
    () => readDraft("observed", isTechniqueList) ?? WORKED_EXAMPLE,
  );
  useEffect(() => writeDraft("observed", observed), [observed]);
  const catalogue = useAsync(() => api.catalogue(), []);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [stage, setStage] = useState<StageResponse | null>(null);
  const [paths, setPaths] = useState<ReconstructResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  const key = observed.join(",");

  useEffect(() => {
    if (!observed.length) {
      setPrediction(null);
      setStage(null);
      setPaths(null);
      return;
    }
    let active = true;
    setBusy(true);
    setError(null);
    // Reconstruction is capped at eight techniques by the contract, so it is
    // requested only when the input is within range.
    const canReconstruct = observed.length >= 2 && observed.length <= 8;
    Promise.all([
      api.predict(observed, 5),
      api.stage(observed),
      canReconstruct ? api.reconstruct(observed, 3) : Promise.resolve(null),
    ])
      .then(([predicted, located, ordered]) => {
        if (!active) return;
        setPrediction(predicted);
        setStage(located);
        setPaths(ordered);
      })
      .catch((cause) => active && setError(cause))
      .finally(() => active && setBusy(false));
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (catalogue.loading) return <LoadingState label="Loading technique catalogue" />;
  if (catalogue.error) return <ErrorState error={catalogue.error} />;

  const isExample = key === WORKED_EXAMPLE.join(",");

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader
          title="What has been observed?"
          description="Add techniques in the order seen."
          aside={
            !isExample && (
              <button
                type="button"
                onClick={() => setObserved(WORKED_EXAMPLE)}
                className="inline-flex items-center gap-1.5 rounded-md border border-hairline px-2.5 py-1.5 text-[12px] font-medium text-ink-secondary hover:bg-plane hover:text-ink"
              >
                <RotateCcw aria-hidden className="size-3.5" />
                Reset to example
              </button>
            )
          }
        />
        <CardBody>
          <TechniquePicker
            catalogue={catalogue.data ?? []}
            observed={observed}
            onChange={setObserved}
          />
          <SubmitObservations observed={observed} catalogue={catalogue.data ?? []} />
        </CardBody>
      </Card>

      <nav aria-label="Forecast analysis" className="flex flex-wrap gap-1 border-b border-hairline">
        {sections.map((item) => (
          <a key={item.path} href={item.path} aria-current={section === item ? "page" : undefined}
            className={`border-b-2 px-3 py-2 text-sm font-medium ${section === item ? "border-accent text-ink" : "border-transparent text-ink-secondary"}`}
            onClick={(event) => {
              if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
              event.preventDefault();
              navigate(item.path);
            }}>
            {item.label}
          </a>
        ))}
      </nav>

      {error != null && <ErrorState error={error} />}

      {!observed.length && (
        <Card>
          <EmptyState title="Add a technique to begin" icon={Compass}>
            Start with something you have seen — PowerShell, Valid Accounts, or any of
            the {catalogue.data?.length ?? 0} techniques the model knows.
          </EmptyState>
        </Card>
      )}

      {section.path === "/" && observed.length > 0 && (
        <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="space-y-5">
            <Card>
              <CardHeader
                title="What may come next"
                info={
                  <>
                    Several next steps are usually plausible, so read the whole
                    shortlist. The right answer is in the top five 76% of the time,
                    and first only 37%.
                  </>
                }
              />
              {busy && !prediction ? (
                <CardBody className="space-y-3">
                  {[0, 1, 2, 3, 4].map((row) => (
                    <Skeleton key={row} className="h-12" />
                  ))}
                </CardBody>
              ) : prediction ? (
                <div className={busy ? "opacity-60 transition-opacity" : undefined}>
                  <CandidateList candidates={prediction.candidates} />
                </div>
              ) : null}
            </Card>


          </div>

          <div className="space-y-5">
            {prediction && (
              <Card>
                <CardHeader title="Confidence" />
                <CardBody>
                  <ContextPanel context={prediction.context} />
                </CardBody>
              </Card>
            )}

            {prediction && <Caveats caveats={prediction.caveats} />}
          </div>
        </div>
      )}

            {section.path === "/forecast/response" && prediction && (
              <Card>
                <CardHeader
                  title="Get ahead of it"
                  description="What to block and what to watch, for the forecasted techniques."
                  info={
                    <>
                      MITRE ATT&amp;CK mitigations and detection telemetry for the
                      predicted techniques, ranked by how much of the forecast each
                      covers. Expand a mitigation for MITRE's guidance on each
                      technique. This is reference data, not something the model
                      learned.
                    </>
                  }
                />
                <div className={busy ? "opacity-60 transition-opacity" : undefined}>
                  <ResponsePlanPanel
                    key={prediction.candidates.map((c) => c.technique).join(",")}
                    plan={prediction.response}
                    candidates={prediction.candidates}
                  />
                </div>
              </Card>
            )}

      {busy && section.path !== "/" && <p role="status">Updating analysis…</p>}
      {section.path === "/forecast/path" && stage && observed.length > 0 && (
        <Card>
          <CardHeader
            title="Kill chain"
            description="Where the intrusion is, and where it is heading."
            info={
              <>
                ATT&amp;CK groups techniques into 14 attacker goals, roughly in campaign
                order. Filled dots are goals already seen; bars show where the
                predicted next step lands. Attackers do not move strictly left to
                right, so read it as orientation, not progress.
              </>
            }
          />
          <CardBody>
            <KillChainStepper stage={stage} />
          </CardBody>
        </Card>
      )}
            {section.path === "/forecast/path" && paths && paths.orderings.length > 1 && (
              <Card>
                <CardHeader
                  title="Possible orderings"
                  info={
                    <>
                      If you are unsure in what order things happened, these are the
                      most likely orders according to past incidents. Exploratory:
                      this view has no measured accuracy.
                    </>
                  }
                />
                <CardBody>
                  <PathReconstruction result={paths} />
                </CardBody>
              </Card>
            )}

    </div>
  );
}
