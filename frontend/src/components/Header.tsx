import { useRef } from "react";
import { Brand } from "./Brand";
import { ThemeToggle } from "./ThemeToggle";
import { UserMenu } from "./UserMenu";
import type { Account } from "../lib/types";
import { cn } from "../lib/utils";

export type TabId = "predict" | "explore";

export const TABS: { id: TabId; label: string; hint: string }[] = [
  { id: "predict", label: "Forecast", hint: "Rank what the intrusion may do next" },
  { id: "explore", label: "Explore", hint: "Exploratory analysis of the training data" },
];

/**
 * Tabs implement the ARIA tabs pattern by hand rather than pulling in a
 * component library: roving tabindex, arrow-key and Home/End navigation, and
 * aria-controls wired to the panel. Keyboard parity is assessable work, so it
 * is worth owning.
 */
export function Header({
  active,
  onChange,
  account,
}: {
  active: TabId;
  onChange: (id: TabId) => void;
  account: Account;
}) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});

  function onKeyDown(event: React.KeyboardEvent) {
    const order = TABS.map((tab) => tab.id);
    const current = order.indexOf(active);
    let next = current;
    if (event.key === "ArrowRight") next = (current + 1) % order.length;
    else if (event.key === "ArrowLeft") next = (current - 1 + order.length) % order.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = order.length - 1;
    else return;
    event.preventDefault();
    const id = order[next];
    if (!id) return;
    onChange(id);
    refs.current[id]?.focus();
  }

  return (
    <header className="sticky top-0 z-20 border-b border-hairline bg-plane/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center gap-2 px-4 py-3 sm:gap-3 sm:px-6">
        <Brand tagline />

        <nav
          role="tablist"
          aria-label="Views"
          onKeyDown={onKeyDown}
          className="ml-auto flex items-center gap-1 rounded-lg border border-hairline bg-surface p-0.5"
        >
          {TABS.map((tab) => {
            const selected = tab.id === active;
            return (
              <button
                key={tab.id}
                ref={(node) => {
                  refs.current[tab.id] = node;
                }}
                role="tab"
                id={`tab-${tab.id}`}
                aria-selected={selected}
                aria-controls={`panel-${tab.id}`}
                tabIndex={selected ? 0 : -1}
                title={tab.hint}
                onClick={() => onChange(tab.id)}
                className={cn(
                  "rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors",
                  selected
                    ? "bg-accent text-accent-ink"
                    : "text-ink-secondary hover:bg-plane hover:text-ink",
                )}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        <ThemeToggle />
        <UserMenu account={account} />
      </div>
    </header>
  );
}
