/**
 * Per-tab working state (the observed techniques, the open tab) kept in
 * sessionStorage, so a session that expires mid-investigation picks up where
 * it left off after signing back in. Signing out on purpose clears it.
 *
 * Storage can be unavailable (private windows, blocked site data), so every
 * access is guarded and the app works without it.
 */

const PREFIX = "attackcast:";

export function readDraft<T>(key: string, isValid: (value: unknown) => value is T): T | null {
  try {
    const raw = sessionStorage.getItem(PREFIX + key);
    if (raw === null) return null;
    const value: unknown = JSON.parse(raw);
    return isValid(value) ? value : null;
  } catch {
    return null;
  }
}

export function writeDraft(key: string, value: unknown) {
  try {
    sessionStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    /* storage unavailable: the in-memory state still applies */
  }
}

export function clearDrafts() {
  try {
    for (const key of Object.keys(sessionStorage)) {
      if (key.startsWith(PREFIX)) sessionStorage.removeItem(key);
    }
  } catch {
    /* nothing to clear */
  }
}
