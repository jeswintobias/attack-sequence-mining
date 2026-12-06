import { useEffect, useRef, useState } from "react";
import { ChevronDown, LogOut } from "lucide-react";
import { useAuth } from "../lib/auth";
import type { Account } from "../lib/types";
import { cn } from "../lib/utils";

/**
 * The signed-in analyst, and the way out.
 *
 * Implements the ARIA menu-button pattern: the button announces the menu,
 * opening it moves focus to the first item, arrow keys move between items,
 * Escape closes it and returns focus to the button, and a click outside or a
 * Tab away closes it. Only actions that exist are listed; there are no
 * placeholders for features still to come.
 */

const ROLE_LABEL = { analyst: "Analyst", reviewer: "Reviewer", admin: "Administrator" } as const;

function initials(account: Account) {
  const letters = account.name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((word) => word[0]?.toUpperCase() ?? "")
    .join("");
  return letters || account.email[0]?.toUpperCase() || "?";
}

export function UserMenu({ account }: { account: Account }) {
  const { signOut } = useAuth();
  const [open, setOpen] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const items = () =>
    Array.from(menuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? []);

  useEffect(() => {
    if (!open) return;
    items()[0]?.focus();
    const onPointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointer);
    return () => document.removeEventListener("pointerdown", onPointer);
  }, [open]);

  function close(returnFocus = true) {
    setOpen(false);
    if (returnFocus) buttonRef.current?.focus();
  }

  function onMenuKeyDown(event: React.KeyboardEvent) {
    const list = items();
    const index = list.indexOf(document.activeElement as HTMLElement);
    if (event.key === "Escape") close();
    else if (event.key === "Tab") close(false);
    else if (event.key === "ArrowDown") list[(index + 1) % list.length]?.focus();
    else if (event.key === "ArrowUp") list[(index - 1 + list.length) % list.length]?.focus();
    else if (event.key === "Home") list[0]?.focus();
    else if (event.key === "End") list[list.length - 1]?.focus();
    else return;
    if (event.key !== "Tab") event.preventDefault();
  }

  async function onSignOut() {
    setLeaving(true);
    await signOut();
  }

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={buttonRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls="account-menu"
        aria-label={`Account: ${account.name}`}
        onClick={() => setOpen((value) => !value)}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" && !open) {
            event.preventDefault();
            setOpen(true);
          }
        }}
        className={cn(
          "flex items-center gap-2 rounded-lg border border-hairline bg-surface p-0.5 transition-colors hover:bg-plane md:pr-2",
          open && "bg-plane",
        )}
      >
        <span
          aria-hidden
          className="grid size-7 place-items-center rounded-md bg-accent-wash text-[11px] font-semibold text-ink"
        >
          {initials(account)}
        </span>
        <span className="hidden max-w-[9rem] truncate text-[13px] font-medium text-ink md:inline">
          {account.name}
        </span>
        {account.role !== "analyst" && (
          <span className="hidden rounded border border-hairline px-1 text-[11px] text-ink-secondary md:inline">
            {ROLE_LABEL[account.role]}
          </span>
        )}
        <ChevronDown
          aria-hidden
          className={cn(
            "hidden size-3.5 text-ink-muted transition-transform md:block",
            open && "rotate-180",
          )}
        />
      </button>

      {open && (
        <div
          ref={menuRef}
          id="account-menu"
          role="menu"
          aria-label="Account"
          onKeyDown={onMenuKeyDown}
          className="absolute top-full right-0 z-30 mt-2 w-64 rounded-xl border border-hairline bg-raised p-1 shadow-[0_12px_32px_-12px_rgb(0_0_0/0.25)]"
        >
          <div className="px-3 pt-2.5 pb-3">
            <p className="truncate text-[14px] font-medium text-ink">{account.name}</p>
            <p className="truncate text-[12px] text-ink-secondary">{account.email}</p>
            <p className="mt-2 inline-block rounded border border-hairline px-1.5 text-[11px] text-ink-secondary">
              {ROLE_LABEL[account.role]}
            </p>
          </div>
          <div role="separator" className="mx-1 h-px bg-hairline" />
          <button
            type="button"
            role="menuitem"
            tabIndex={-1}
            onClick={onSignOut}
            disabled={leaving}
            className="mt-1 flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-[13px] text-ink hover:bg-plane focus:bg-plane focus-visible:outline-offset-0"
          >
            <LogOut aria-hidden className="size-4 text-ink-muted" />
            {leaving ? "Signing out…" : "Sign out"}
          </button>
        </div>
      )}
    </div>
  );
}
