import { CircleSlash, FlaskConical, Scale, ShieldCheck } from "lucide-react";
import type { HeldOutTest, ModelCard } from "../lib/types";
import { Card, CardBody, CardHeader } from "./ui/Card";
import { InfoTip } from "./ui/InfoTip";

/**
 * The one number no decision was tuned on: the sealed test split, opened once
 * after the model was frozen (DEC-26). Shown beside the cross-validated
 * headline so a reader can see the two agree.
 */
function HeldOutTestRow({ test }: { test: HeldOutTest }) {
  const m = test.measured;
  const cells = [
    { label: "top-1", value: m.seq_top_1, ci: m.seq_top_1_ci },
    { label: "top-3", value: m.seq_top_3 },
    { label: "top-5", value: m.seq_top_5, ci: m.seq_top_5_ci },
    { label: "MRR", value: m.seq_mrr, ci: m.seq_mrr_ci },
  ];
  return (
    <div className="mt-4 rounded-md border border-hairline px-3 py-2.5">
      <div className="mb-2 flex items-center gap-1.5 text-[12px] text-ink-secondary">
        <ShieldCheck aria-hidden className="size-3.5 text-accent" />
        <span>
          Confirmed on {test.sequences.toLocaleString()} unseen incident sequences
        </span>
        <InfoTip label="About the held-out test">
          These sequences were set aside before any modelling and opened once,
          after the model was frozen. Nothing was tuned on them. Ranges are 95%
          bootstrap intervals over sequences. The lead over the Markov-2
          baseline is {test.vs_markov2.lightgbm_minus_markov2.toFixed(3)} MRR
          (95% CI {test.vs_markov2.ci[0].toFixed(3)} to{" "}
          {test.vs_markov2.ci[1].toFixed(3)}).
        </InfoTip>
      </div>
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {cells.map((cell) => (
          <div key={cell.label}>
            <dt className="text-[11px] text-ink-muted">{cell.label}</dt>
            <dd className="font-mono text-[15px] font-semibold text-ink">
              {cell.value.toFixed(3)}
            </dd>
            {cell.ci && (
              <p className="font-mono text-[10.5px] text-ink-muted">
                {cell.ci[0].toFixed(3)}–{cell.ci[1].toFixed(3)}
              </p>
            )}
          </div>
        ))}
      </dl>
    </div>
  );
}

/**
 * The evaluation, shown in the product.
 *
 * Including the negative results is deliberate. Four documented approaches —
 * mined pattern features, tactic abstraction, graph embeddings, fixed-weight
 * ensembling — were measured and did not help, and a reader deserves to see
 * what was tried alongside what shipped. A results panel that lists only
 * successes invites the question of what was omitted.
 */
export function ModelPerformance({ card }: { card: ModelCard }) {
  const measured = card.evaluation.measured as Record<string, number>;
  const calibration = card.calibration as Record<string, number | string>;
  const test = card.held_out_test;

  const headline = [
    { label: "top-1", value: measured.seq_top_1, note: "one guess" },
    { label: "top-3", value: measured.seq_top_3, note: "three" },
    { label: "top-5", value: measured.seq_top_5, note: "the shortlist" },
    { label: "MRR", value: measured.seq_mrr, note: "mean reciprocal rank" },
  ];

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader
          title="How well it performs"
          description="5-fold cross-validation over 2,178 incident sequences (11,105 prediction points)."
          info={
            <>
              Top-1 is low because several next steps are genuinely plausible: a
              two-technique context is followed by about 6 different techniques on
              average. The top-5 shortlist is the number to read.
            </>
          }
          aside={
            <span className="inline-flex items-center gap-1.5 text-[12px] text-ink-secondary">
              <FlaskConical aria-hidden className="size-3.5 text-accent" />
              {measured.n_folds ?? 5} folds
            </span>
          }
        />
        <CardBody>
          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {headline.map((stat) => (
              <div key={stat.label}>
                <dt className="text-[12px] text-ink-secondary">{stat.label}</dt>
                <dd className="font-mono text-[24px] font-semibold leading-tight tracking-tight text-ink">
                  {stat.value?.toFixed(3)}
                </dd>
                <p className="text-[11px] text-ink-muted">{stat.note}</p>
              </div>
            ))}
          </dl>

          {test && <HeldOutTestRow test={test} />}

          <dl className="mt-4 grid gap-x-6 gap-y-2 text-[12px] sm:grid-cols-2">
            <div className="flex justify-between gap-3 border-t border-hairline pt-2">
              <dt className="text-ink-secondary">Macro recall across classes</dt>
              <dd className="font-mono text-ink">{measured.seq_macro_recall?.toFixed(3)}</dd>
            </div>
            <div className="flex justify-between gap-3 border-t border-hairline pt-2">
              <dt className="text-ink-secondary">Spread across folds (MRR sd)</dt>
              <dd className="font-mono text-ink">
                {measured.seq_mrr_sd_across_folds?.toFixed(4)}
              </dd>
            </div>
            <div className="flex justify-between gap-3 border-t border-hairline pt-2">
              <dt className="text-ink-secondary">Training sequences</dt>
              <dd className="font-mono text-ink">{card.sequences.toLocaleString()}</dd>
            </div>
            <div className="flex justify-between gap-3 border-t border-hairline pt-2">
              <dt className="text-ink-secondary">Technique classes</dt>
              <dd className="font-mono text-ink">{card.label_classes}</dd>
            </div>
          </dl>
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Calibration"
          description="Does 40% mean right 40% of the time?"
          info={
            <>
              The raw model was over-confident. Temperature scaling, fitted on
              held-out folds, brings stated confidence in line with observed
              accuracy on average.
            </>
          }
          aside={<Scale aria-hidden className="size-4 text-ink-muted" />}
        />
        <CardBody>
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <p className="text-[12px] text-ink-secondary">Error before correction</p>
              <p className="font-mono text-[18px] font-semibold text-ink">
                {Number(calibration.ece_before).toFixed(4)}
              </p>
            </div>
            <div>
              <p className="text-[12px] text-ink-secondary">After temperature scaling</p>
              <p className="font-mono text-[18px] font-semibold text-accent">
                {Number(calibration.ece_after).toFixed(4)}
              </p>
            </div>
            <div>
              <p className="text-[12px] text-ink-secondary">Stated vs observed</p>
              <p className="font-mono text-[18px] font-semibold text-ink">
                {Number(calibration.mean_confidence_after).toFixed(3)} /{" "}
                {Number(calibration.observed_accuracy).toFixed(3)}
              </p>
            </div>
          </div>
          {test && (
            <p className="mt-3 border-t border-hairline pt-2 text-[12px] text-ink-secondary">
              On the held-out test sequences the shown confidence averages{" "}
              <span className="font-mono text-ink">
                {test.calibration.mean_displayed_top1_probability.toFixed(3)}
              </span>{" "}
              against an observed top-1 hit rate of{" "}
              <span className="font-mono text-ink">
                {test.calibration.observed_top1_accuracy.toFixed(3)}
              </span>{" "}
              (error{" "}
              <span className="font-mono text-ink">
                {test.calibration.ece_displayed.toFixed(4)}
              </span>
              ), so the correction holds on data it never saw.
            </p>
          )}
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="What was tried and did not work"
          description="Measured under the same protocol; none improved the model."
          aside={<CircleSlash aria-hidden className="size-4 text-ink-muted" />}
        />
        <CardBody>
          <ul className="space-y-2">
            {card.known_negative_results.map((result, index) => (
              <li key={index} className="flex gap-2.5 text-[13px] leading-snug">
                <span
                  aria-hidden
                  className="mt-1.5 size-1.5 shrink-0 rounded-full bg-ink-muted"
                />
                <span className="text-ink-secondary">{result}</span>
              </li>
            ))}
          </ul>
          
        </CardBody>
      </Card>
    </div>
  );
}
