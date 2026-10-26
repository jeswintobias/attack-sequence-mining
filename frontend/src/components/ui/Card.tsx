import type { ReactNode } from "react";
import { cn } from "../../lib/utils";
import { InfoTip } from "./InfoTip";

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <section
      className={cn(
        "rounded-xl border border-hairline bg-surface shadow-[0_1px_2px_rgb(0_0_0/0.04)]",
        className,
      )}
    >
      {children}
    </section>
  );
}

export function CardHeader({
  title,
  description,
  aside,
  info,
}: {
  title: string;
  description?: ReactNode;
  aside?: ReactNode;
  info?: ReactNode;
}) {
  return (
    <header className="flex items-start justify-between gap-4 border-b border-hairline px-5 py-4">
      <div className="min-w-0">
        <h2 className="flex items-center gap-1 text-[15px] font-semibold tracking-tight text-ink">
          {title}
          {info && <InfoTip label={`About ${title}`}>{info}</InfoTip>}
        </h2>
        {description && (
          <p className="mt-0.5 text-[13px] leading-snug text-ink-secondary">{description}</p>
        )}
      </div>
      {aside && <div className="shrink-0">{aside}</div>}
    </header>
  );
}

export function CardBody({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cn("px-5 py-4", className)}>{children}</div>;
}
