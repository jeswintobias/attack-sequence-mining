import { useSyncExternalStore } from "react";

/**
 * The app has three addresses (/, /sign-in, /create-account), which does not
 * justify a routing library. The path lives in the browser's history and React
 * subscribes to it, so back and forward work and a reload lands on the same
 * page (the API serves index.html for these paths).
 */

const NAVIGATE_EVENT = "attackcast:navigate";

function subscribe(onChange: () => void) {
  window.addEventListener("popstate", onChange);
  window.addEventListener(NAVIGATE_EVENT, onChange);
  return () => {
    window.removeEventListener("popstate", onChange);
    window.removeEventListener(NAVIGATE_EVENT, onChange);
  };
}

export function usePath(): string {
  return useSyncExternalStore(subscribe, () => window.location.pathname);
}

export function navigate(path: string, { replace = false }: { replace?: boolean } = {}) {
  if (window.location.pathname === path) return;
  if (replace) window.history.replaceState(null, "", path);
  else window.history.pushState(null, "", path);
  window.dispatchEvent(new Event(NAVIGATE_EVENT));
}
