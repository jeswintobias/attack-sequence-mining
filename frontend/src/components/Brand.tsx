import { Radar } from "lucide-react";

/**
 * The AttackCast mark and name, shared by the app header and the sign-in page.
 * In the header (`tagline`) the words give way to the tabs on phones; the mark
 * stays, and the page title still names the app.
 */
export function Brand({ tagline = false }: { tagline?: boolean }) {
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <span
        aria-hidden
        className="grid size-8 shrink-0 place-items-center rounded-lg bg-accent text-accent-ink"
      >
        <Radar className="size-[18px]" />
      </span>
      <div className={tagline ? "hidden min-w-0 leading-tight sm:block" : "min-w-0 leading-tight"}>
        <p className="text-[15px] font-semibold tracking-tight text-ink">AttackCast</p>
        {tagline && (
          <p className="truncate text-[12px] text-ink-secondary">
            Where the intrusion goes next, ranked by evidence
          </p>
        )}
      </div>
    </div>
  );
}
