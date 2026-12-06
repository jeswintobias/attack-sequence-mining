/**
 * Mirrors `password_problems` in src/serve/accounts.py for live feedback while
 * typing. The server re-checks every password, so this is a convenience, not
 * the authority. Length, not composition, is what is asked for (NIST SP
 * 800-63B): there is no "one symbol, one digit" rule.
 */

export const MIN_PASSWORD = 12;
export const MAX_PASSWORD = 128;
const COMMON_FRAGMENTS = ["password", "passw0rd", "qwerty", "attackcast", "letmein", "iloveyou"];

export interface PasswordRule {
  id: string;
  label: string;
  met: boolean;
  error: string;
}

export function passwordRules(password: string, email: string): PasswordRule[] {
  const length = [...password].length;
  const lowered = password.toLowerCase();
  const local = email.trim().toLowerCase().split("@")[0] ?? "";
  const common =
    COMMON_FRAGMENTS.some((fragment) => lowered.includes(fragment)) ||
    new Set(password).size < 4 ||
    /^\d+$/.test(password);
  return [
    {
      id: "length",
      label: `At least ${MIN_PASSWORD} characters`,
      met: length >= MIN_PASSWORD && length <= MAX_PASSWORD,
      error:
        length > MAX_PASSWORD
          ? `Use at most ${MAX_PASSWORD} characters.`
          : `Use at least ${MIN_PASSWORD} characters. A short phrase works well.`,
    },
    {
      id: "email",
      label: "Leaves out your email name",
      met: password.length > 0 && !(local.length >= 3 && lowered.includes(local)),
      error: "Leave your email name out of the password.",
    },
    {
      id: "common",
      label: "Avoids common patterns like “password” or “123456”",
      met: password.length > 0 && !common,
      error: "That password follows a common pattern. Try a few unrelated words.",
    },
  ];
}
