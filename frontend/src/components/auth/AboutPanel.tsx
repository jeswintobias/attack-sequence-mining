import { ArrowUpRight } from "lucide-react";
import type { ModelCard } from "../../lib/types";
import { cn, formatCount, formatPercent } from "../../lib/utils";
import { Skeleton } from "../ui/Skeleton";

/**
 * What AttackCast is, shown beside the sign-in form.
 *
 * Every figure is read from the public model card (/api/meta) at load time, so
 * the page cannot drift from the shipped model. If the card cannot be read the
 * figures are left out rather than replaced with remembered numbers.
 */

const REPOSITORY = "https://github.com/jeswintobias/attack-sequence-mining";

const TACTICS = [
  "Reconnaissance", "Resource Development", "Initial Access", "Execution", "Persistence",
  "Privilege Escalation", "Defense Evasion", "Credential Access", "Discovery",
  "Lateral Movement", "Collection", "Command and Control", "Exfiltration", "Impact",
];
// Illustration only: an intrusion seen at Initial Access and Execution, with
// Persistence and Defense Evasion among the likely next steps.
const OBSERVED = new Set([2, 3]);
const LIKELY = new Set([4, 6]);

function builtOn(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

export function Description({ card }: { card: ModelCard | null }) {
  return (
    <p className="text-[15px] leading-relaxed text-ink-secondary">
      AttackCast ranks the ATT&amp;CK techniques most likely to follow the ones you have
      observed, learned from{" "}
      {card ? `${formatCount(card.sequences)} documented` : "documented"} intrusion sequences,
      and suggests the MITRE mitigations and telemetry that cover them.
    </p>
  );
}

export function Facts({ card, loading }: { card: ModelCard | null; loading: boolean }) {
  if (loading) {
    return (
      <div className="grid grid-cols-3 gap-6">
        {[0, 1, 2].map((index) => (
          <Skeleton key={index} className="h-12" />
        ))}
      </div>
    );
  }
  if (!card) return null;
  const topFive = card.evaluation.measured.seq_top_5;
  const facts = [
    { label: "Intrusion sequences", value: formatCount(card.sequences) },
    { label: "Techniques it forecasts", value: formatCount(card.label_classes) },
    ...(typeof topFive === "number"
      ? [{ label: "Right answer in top 5", value: formatPercent(topFive) }]
      : []),
  ];
  return (
    <div>
      <dl className="grid grid-cols-3 gap-6">
        {facts.map((fact) => (
          <div key={fact.label} className="flex flex-col justify-between">
            <dt className="text-[12px] leading-snug text-ink-muted">{fact.label}</dt>
            <dd className="mt-1 text-[24px] font-semibold tracking-tight text-ink tabular-nums">
              {fact.value}
            </dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-[12px] text-ink-muted">
        Cross-validated over {String(card.evaluation.measured.n_folds ?? 5)} folds · model built{" "}
        {builtOn(card.built_at)}
      </p>
    </div>
  );
}

function KillChainIllustration() {
  return (
    <figure>
      <div aria-hidden className="flex items-center">
        {TACTICS.map((tactic, index) => {
          const observed = OBSERVED.has(index);
          const likely = LIKELY.has(index);
          return (
            <div key={tactic} className="flex flex-1 items-center last:flex-none">
              <span
                title={tactic}
                className={cn(
                  "size-3 shrink-0 rounded-full",
                  observed && "bg-accent",
                  likely && "border-2 border-accent bg-surface",
                  !observed && !likely && "border border-axis bg-surface",
                )}
              />
              {index < TACTICS.length - 1 && (
                <span
                  className={cn(
                    "h-px flex-1",
                    OBSERVED.has(index) && OBSERVED.has(index + 1) ? "bg-accent" : "bg-hairline",
                  )}
                />
              )}
            </div>
          );
        })}
      </div>
      <div aria-hidden className="mt-2 flex justify-between text-[11px] text-ink-muted">
        <span>Reconnaissance</span>
        <span>Impact</span>
      </div>
      <figcaption className="mt-4 text-[12px] text-ink-secondary">
        Illustration: every forecast is placed on the 14-tactic ATT&amp;CK kill chain.
        <span aria-hidden className="mt-2 flex items-center gap-4 text-ink-muted">
          <span className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full bg-accent" /> observed
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full border-2 border-accent bg-surface" /> likely next
          </span>
        </span>
      </figcaption>
    </figure>
  );
}

export function Provenance() {
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] text-ink-muted">
      <span>Research project · Analytics and Systems of Big Data · IIITDM Kancheepuram</span>
      <span aria-hidden>·</span>
      <a
        href={REPOSITORY}
        target="_blank"
        rel="noreferrer"
        className="inline-flex items-center gap-0.5 text-ink-secondary underline decoration-hairline underline-offset-2 hover:text-ink hover:decoration-ink-muted"
      >
        Source on GitHub
        <ArrowUpRight aria-hidden className="size-3" />
      </a>
    </p>
  );
}

/** The full panel, for wide screens. */
export function AboutPanel({ card, loading }: { card: ModelCard | null; loading: boolean }) {
  return (
    <div className="flex h-full flex-col px-12 pt-24 pb-10 xl:px-16">
      <div className="my-auto max-w-xl">
        <p className="text-[13px] font-medium text-accent">Next-technique forecasting</p>
        <h2 className="mt-3 text-[32px] leading-[1.15] font-semibold tracking-tight text-balance text-ink">
          Where the intrusion goes next, ranked by evidence.
        </h2>
        <div className="mt-4">
          <Description card={card} />
        </div>
        <div className="mt-10 border-t border-hairline pt-8">
          <Facts card={card} loading={loading} />
        </div>
        <div className="mt-12">
          <KillChainIllustration />
        </div>
      </div>
      <div className="mt-10">
        <Provenance />
      </div>
    </div>
  );
}
