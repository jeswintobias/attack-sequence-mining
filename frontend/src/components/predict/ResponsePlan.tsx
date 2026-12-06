import { useState } from "react";
import { ChevronDown, Info } from "lucide-react";
import type { Candidate, Mitigation, ResponsePlan } from "../../lib/types";
import { cn, formatPercent } from "../../lib/utils";
import { TechniqueBadge } from "../ui/Badge";

/**
 * What to do about the shortlist: MITRE ATT&CK mitigations and the telemetry
 * that detects the predicted techniques.
 *
 * Both lists are ranked by how much of the forecast they cover, so a control
 * that blocks two likely next steps comes before one that blocks a single
 * unlikely step. This is reference data joined onto the forecast, not something
 * the model learned, and the panel says where it comes from.
 */

function CoverageBar({ value }: { value: number }) {
  const width = Math.max(value * 100, value > 0 ? 1.5 : 0);
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-hairline" aria-hidden>
      <div className="h-full rounded-full bg-accent" style={{ width: `${width}%` }} />
    </div>
  );
}

function Coverage({ value }: { value: number }) {
  return (
    <div className="mt-2 flex items-center gap-3">
      <div className="min-w-0 flex-1">
        <CoverageBar value={value} />
      </div>
      <span className="w-11 shrink-0 text-right font-mono text-[12px] text-ink">
        {formatPercent(value)}
      </span>
    </div>
  );
}

function Provenance({ mitigation }: { mitigation: Mitigation }) {
  if (mitigation.relation === "replacement") {
    return (
      <p className="mt-1 text-[11px] text-ink-muted">
        Inherited from {mitigation.via}, which replaced this technique in the
        current ATT&amp;CK release.
      </p>
    );
  }
  if (mitigation.relation === "sub-technique") {
    return (
      <p className="mt-1 text-[11px] text-ink-muted">
        MITRE lists this under sub-technique {mitigation.via}.
      </p>
    );
  }
  return null;
}

function Row({
  open,
  onToggle,
  id,
  children,
  detail,
}: {
  open: boolean;
  onToggle: () => void;
  id: string;
  children: React.ReactNode;
  detail: React.ReactNode;
}) {
  return (
    <li>
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        aria-controls={id}
        className="flex w-full items-start gap-3 px-5 py-3 text-left hover:bg-plane"
      >
        <div className="min-w-0 flex-1">{children}</div>
        <ChevronDown
          aria-hidden
          className={cn(
            "mt-0.5 size-4 shrink-0 text-ink-muted transition-transform",
            open && "rotate-180",
          )}
        />
      </button>
      {open && (
        <div id={id} className="border-t border-hairline bg-plane px-5 py-3 text-[12px]">
          {detail}
        </div>
      )}
    </li>
  );
}

function Covers({ techniques }: { techniques: string[] }) {
  return (
    <span className="flex flex-wrap items-center gap-1">
      <span className="text-[11px] text-ink-muted">covers</span>
      {techniques.map((technique) => (
        <TechniqueBadge key={technique} id={technique} className="px-1 py-0 text-[11px]" />
      ))}
    </span>
  );
}

function Note({ techniques, children }: { techniques: string[]; children: React.ReactNode }) {
  return (
    <p className="flex gap-2 border-t border-hairline px-5 py-2.5 text-[12px] text-ink-secondary">
      <Info aria-hidden className="mt-0.5 size-3.5 shrink-0 text-ink-muted" />
      <span>
        {techniques.map((technique, index) => (
          <span key={technique}>
            {index > 0 && ", "}
            <span className="font-mono text-ink">{technique}</span>
          </span>
        ))}
        {children}
      </span>
    </p>
  );
}

const LOG_SOURCE_LIMIT = 8;

export function ResponsePlanPanel({
  plan,
  candidates,
}: {
  plan: ResponsePlan;
  candidates: Candidate[];
}) {
  const [open, setOpen] = useState<string | null>(plan.actions[0]?.id ?? null);
  const byTechnique = new Map(candidates.map((c) => [c.technique, c]));
  const toggle = (key: string) => setOpen(open === key ? null : key);
  // Default the lists so a response from an older API build cannot blank the page.
  const noMitigation = plan.no_mitigation ?? [];
  const notInAttack = plan.not_in_attack ?? [];

  return (
    <div>
      <h3 className="px-5 pt-4 pb-1 text-[12px] font-medium text-ink-secondary">
        Mitigations to prioritise
      </h3>
      {plan.actions.length ? (
        <ul className="divide-y divide-hairline">
          {plan.actions.map((action) => (
            <Row
              key={action.id}
              id={`action-${action.id}`}
              open={open === action.id}
              onToggle={() => toggle(action.id)}
              detail={
                <ul className="space-y-3">
                  {action.covers.map((technique) => {
                    const candidate = byTechnique.get(technique);
                    const mitigation = candidate?.mitigations.find((m) => m.id === action.id);
                    if (!candidate || !mitigation) return null;
                    return (
                      <li key={technique}>
                        <p className="mb-0.5 flex flex-wrap items-center gap-1.5 font-medium text-ink">
                          <TechniqueBadge id={technique} className="px-1 py-0 text-[11px]" />
                          {candidate.name ?? technique}
                        </p>
                        <p className="leading-relaxed text-ink-secondary">{mitigation.guidance}</p>
                        <Provenance mitigation={mitigation} />
                      </li>
                    );
                  })}
                </ul>
              }
            >
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <TechniqueBadge id={action.id} />
                <span className="text-[14px] font-medium text-ink">{action.name}</span>
              </div>
              <Coverage value={action.coverage} />
              <div className="mt-1.5">
                <Covers techniques={action.covers} />
              </div>
            </Row>
          ))}
        </ul>
      ) : (
        <p className="px-5 pb-3 text-[12px] text-ink-secondary">
          MITRE lists no preventive mitigation for any shortlisted technique.
        </p>
      )}

      {noMitigation.length > 0 && (
        <Note techniques={noMitigation}>
          : MITRE lists no preventive mitigation, usually because the technique abuses
          normal system features. Detection below is the main defence.
        </Note>
      )}
      {notInAttack.length > 0 && (
        <Note techniques={notInAttack}>
          : not in the current Enterprise ATT&amp;CK release (a legacy or other-matrix id),
          so there is no MITRE guidance to show.
        </Note>
      )}

      <h3 className="border-t border-hairline px-5 pt-4 pb-1 text-[12px] font-medium text-ink-secondary">
        Telemetry to watch
      </h3>
      <ul className="divide-y divide-hairline">
        {plan.watch.map((item) => {
          const key = `watch-${item.data_component}`;
          const extra = item.log_sources.length - LOG_SOURCE_LIMIT;
          return (
            <Row
              key={key}
              id={key.replace(/\W+/g, "-")}
              open={open === key}
              onToggle={() => toggle(key)}
              detail={
                <>
                  <p className="mb-1.5 font-medium text-ink">Log sources MITRE's analytics read</p>
                  <ul className="space-y-1">
                    {item.log_sources.slice(0, LOG_SOURCE_LIMIT).map((source) => (
                      <li key={source} className="font-mono text-[11px] text-ink-secondary">
                        {source}
                      </li>
                    ))}
                  </ul>
                  {extra > 0 && <p className="mt-1 text-[11px] text-ink-muted">+{extra} more</p>}
                </>
              }
            >
              <span className="text-[14px] font-medium text-ink">{item.data_component}</span>
              <Coverage value={item.coverage} />
              <div className="mt-1.5">
                <Covers techniques={item.covers} />
              </div>
            </Row>
          );
        })}
      </ul>

      <p className="border-t border-hairline px-5 py-2.5 text-[11px] text-ink-muted">
        {plan.source}. General guidance for these techniques, not tailored to your
        environment.
      </p>
    </div>
  );
}
