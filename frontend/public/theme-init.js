// Stamp the resolved theme before first paint so there is no flash.
try {
  const stored = localStorage.getItem("attackcast-theme");
  const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  document.documentElement.dataset.theme = stored === "light" || stored === "dark" ? stored : system;
} catch { document.documentElement.dataset.theme = "light"; }
