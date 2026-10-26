import type { EdaChartData } from "../../lib/types";
import { BarChart } from "./BarChart";
import { ChartHost, Legend, SERIES, Tooltip, compact, toNumber, useTooltip } from "./primitives";

/**
 * Charts for the EDA outputs that are not a plain category→value list: single
 * test results, pairwise counts, technique sequences and paired rankings.
 */

/* ---------------------------------------------------- permutation test */

/** Real statistic against the shuffled null band, on a 0–1 asymmetry axis. */
export function NullTest({ chart }: { chart: EdaChartData }) {
  const row = chart.records[0] ?? {};
  const real = toNumber(row.real_mean_asymmetry);
  const low = toNumber(row["shuffled_p2.5"]);
  const high = toNumber(row["shuffled_p97.5"]);
  const mean = toNumber(row.shuffled_mean);
  const p = toNumber(row.p_value);
  const pairs = toNumber(row.n_qualifying_pairs);
  const shuffles = toNumber(row.n_shuffles);
  const pct = (value: number) => `${Math.min(Math.max(value, 0), 1) * 100}%`;

  return (
    <div className="space-y-5">
      <dl className="grid grid-cols-3 gap-4">
        {[
          ["Real asymmetry", real.toFixed(2)],
          ["Shuffled mean", mean.toFixed(2)],
          ["p-value", p < 0.01 ? "< 0.01" : p.toFixed(3)],
        ].map(([label, value]) => (
          <div key={label}>
            <dt className="text-[12px] text-ink-secondary">{label}</dt>
            <dd className="font-mono text-[22px] font-semibold leading-tight text-ink">{value}</dd>
          </div>
        ))}
      </dl>

      <div>
        <div className="relative h-14">
          {/* axis */}
          <div className="absolute inset-x-0 top-7 h-px bg-axis" />
          {/* null band: 95% of shuffles fall here */}
          <div
            className="absolute top-4 h-6 rounded-[4px] bg-ink-muted/25"
            style={{ left: pct(low), width: `calc(${pct(high)} - ${pct(low)})`, minWidth: 6 }}
          />
          <div
            className="absolute top-3 h-8 w-0.5 bg-ink-muted"
            style={{ left: pct(mean) }}
          />
          {/* the real data */}
          <div
            className="absolute top-[22px] size-3 -translate-x-1/2 rounded-full ring-2 ring-surface"
            style={{ left: pct(real), backgroundColor: SERIES[0] }}
          />
          <span
            className="absolute top-0 -translate-x-1/2 whitespace-nowrap text-[11px] font-medium text-ink"
            style={{ left: pct(real) }}
          >
            real data
          </span>
        </div>
        <div className="flex justify-between font-mono text-[10px] text-ink-muted">
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
            <span key={tick}>{tick}</span>
          ))}
        </div>
        <div className="mt-2 flex flex-wrap gap-x-4 text-[12px] text-ink-secondary">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-full" style={{ backgroundColor: SERIES[0] }} />
            real ordering
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-4 rounded-sm bg-ink-muted/25" />
            95% of {shuffles} shuffles
          </span>
          <span className="ml-auto text-ink-muted">{pairs} technique pairs</span>
        </div>
      </div>
    </div>
  );
}

/* ---------------------------------------------------- pair direction */

/** A→B against B→A counts for the busiest pairs, diverging from a centre line. */
export function PairDirections({ chart, limit = 15 }: { chart: EdaChartData; limit?: number }) {
  const { tip, show, hide } = useTooltip();
  const rows = chart.records
    .map((record) => ({
      a: String(record.A),
      b: String(record.B),
      ab: toNumber(record.n_AB),
      ba: toNumber(record.n_BA),
    }))
    .sort((x, y) => y.ab + y.ba - (x.ab + x.ba))
    .slice(0, limit);
  const max = Math.max(...rows.flatMap((row) => [row.ab, row.ba]), 1);

  return (
    <ChartHost>
      <div className="mb-2 grid grid-cols-[1fr_7.5rem_1fr] text-[11px] text-ink-muted">
        <span className="text-right">B before A</span>
        <span />
        <span>A before B</span>
      </div>
      <div className="space-y-1">
        {rows.map((row) => (
          <div
            key={`${row.a}-${row.b}`}
            className="grid grid-cols-[1fr_7.5rem_1fr] items-center rounded hover:bg-plane"
            onMouseMove={(event) =>
              show(
                event,
                <>
                  <span className="font-mono">{row.a} → {row.b}</span>:{" "}
                  <strong>{row.ab.toLocaleString()}</strong>
                  <br />
                  <span className="font-mono">{row.b} → {row.a}</span>:{" "}
                  <strong>{row.ba.toLocaleString()}</strong>
                </>,
              )
            }
            onMouseLeave={hide}
          >
            <div className="flex items-center justify-end gap-1.5">
              <span className="font-mono text-[10px] text-ink-secondary">{compact(row.ba)}</span>
              <div
                className="h-3 rounded-l-[4px]"
                style={{ width: `${(row.ba / max) * 100}%`, backgroundColor: SERIES[1] }}
              />
            </div>
            <span className="truncate px-2 text-center font-mono text-[11px] text-ink">
              {row.a} · {row.b}
            </span>
            <div className="flex items-center gap-1.5">
              <div
                className="h-3 rounded-r-[4px]"
                style={{ width: `${(row.ab / max) * 100}%`, backgroundColor: SERIES[0] }}
              />
              <span className="font-mono text-[10px] text-ink-secondary">{compact(row.ab)}</span>
            </div>
          </div>
        ))}
      </div>
      <Legend
        items={[
          { label: "A then B", color: SERIES[0] },
          { label: "B then A", color: SERIES[1] },
        ]}
      />
      <Tooltip tip={tip} />
    </ChartHost>
  );
}

/* ---------------------------------------------------- sequences */

function parseList(raw: unknown): string[] {
  return String(raw ?? "")
    .replace(/[[\]'"]/g, "")
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
}

/** Repeated sequences: the techniques as chips, with a count bar beneath. */
export function SequenceBars({ chart }: { chart: EdaChartData }) {
  const rows = chart.records.map((record) => ({
    steps: parseList(record.tid),
    count: toNumber(record.row_count),
  }));
  const max = Math.max(...rows.map((row) => row.count), 1);

  return (
    <ol className="space-y-3">
      {rows.map((row, index) => (
        <li key={index} className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {row.steps.map((step, position) => (
              <span key={position} className="inline-flex items-center gap-1">
                {position > 0 && <span className="text-[10px] text-ink-muted">→</span>}
                <code className="rounded bg-plane px-1.5 py-0.5 font-mono text-[11px] text-ink">
                  {step}
                </code>
              </span>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <div className="h-2.5 flex-1">
              <div
                className="h-full rounded-r-[4px]"
                style={{ width: `${(row.count / max) * 100}%`, backgroundColor: SERIES[0] }}
              />
            </div>
            <span className="w-12 text-right font-mono text-[11px] text-ink-secondary">
              {row.count.toLocaleString()}
            </span>
          </div>
        </li>
      ))}
    </ol>
  );
}

/* ---------------------------------------------------- first / last */

export function FirstLast({ chart }: { chart: EdaChartData }) {
  const side = (technique: string, count: string) =>
    chart.records.map((record) => ({
      label: String(record[technique]),
      values: [toNumber(record[count])],
    }));
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <div>
        <p className="mb-2 text-[12px] font-medium text-ink">Opens the incident</p>
        <BarChart rows={side("first_technique", "first_count")} seriesNames={["sequences"]} />
      </div>
      <div>
        <p className="mb-2 text-[12px] font-medium text-ink">Closes the incident</p>
        <BarChart rows={side("last_technique", "last_count")} seriesNames={["sequences"]} />
      </div>
    </div>
  );
}
