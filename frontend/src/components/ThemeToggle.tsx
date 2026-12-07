import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

type Choice = "light" | "dark" | "system";
const KEY = "attackcast-theme";

function resolve(choice: Choice): "light" | "dark" {
  if (choice !== "system") return choice;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function ThemeToggle() {
  const [choice, setChoice] = useState<Choice>(() => {
    try {
      const stored = localStorage.getItem(KEY);
      return stored === "light" || stored === "dark" ? stored : "system";
    } catch {
      return "system";
    }
  });

  const [systemTheme, setSystemTheme] = useState(() => resolve("system"));
  const current = choice === "system" ? systemTheme : choice;
  const next = current === "dark" ? "light" : "dark";

  useEffect(() => {
    document.documentElement.dataset.theme = resolve(choice);
    try {
      if (choice === "system") localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, choice);
    } catch {
      /* private browsing: the in-memory choice still applies */
    }
    if (choice !== "system") return;
    // Follow the OS while "system" is selected.
    const query = matchMedia("(prefers-color-scheme: dark)");
    const sync = () => {
      const theme = resolve("system");
      setSystemTheme(theme);
      document.documentElement.dataset.theme = theme;
    };
    sync();
    query.addEventListener("change", sync);
    return () => query.removeEventListener("change", sync);
  }, [choice]);

  return (
    <button
      type="button"
      aria-label={`Switch to ${next} mode`}
      title={`Switch to ${next} mode`}
      onClick={() => setChoice(next)}
      className="relative grid size-9 place-items-center rounded-lg border border-hairline bg-surface text-ink-secondary hover:text-ink"
    >
      <Sun aria-hidden className={`absolute size-4 motion-safe:transition-all ${next === "light" ? "scale-100 opacity-100" : "rotate-90 scale-50 opacity-0"}`} />
      <Moon aria-hidden className={`absolute size-4 motion-safe:transition-all ${next === "dark" ? "scale-100 opacity-100" : "-rotate-90 scale-50 opacity-0"}`} />
    </button>
  );
}
