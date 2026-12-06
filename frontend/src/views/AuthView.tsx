import { useEffect, useRef, useState, type FormEvent } from "react";
import { ChevronDown, Loader2, LockKeyhole } from "lucide-react";
import { ApiError, api } from "../lib/api";
import { useAuth, type SignedOutReason } from "../lib/auth";
import { navigate } from "../lib/router";
import { passwordRules } from "../lib/passwordRules";
import { useAsync } from "../lib/useAsync";
import { Brand } from "../components/Brand";
import { ThemeToggle } from "../components/ThemeToggle";
import { Callout } from "../components/ui/Callout";
import { PasswordField, TextField } from "../components/auth/Field";
import { AboutPanel, Description, Facts, Provenance } from "../components/auth/AboutPanel";

/**
 * Sign in and create account: two addresses, one component, so the email
 * typed on one survives a switch to the other without being put in the URL.
 *
 * Validation runs on submit and then live, so nobody is told off for a field
 * they have not finished. Server failures each get their own wording: a wrong
 * password, a server that cannot be reached and a server fault are different
 * problems and the page never blames the analyst for the last two.
 */

export type AuthMode = "sign-in" | "create";

type FieldName = "name" | "email" | "password";
type Errors = Partial<Record<FieldName, string>>;

interface Failure {
  kind: "credentials" | "exists" | "throttled" | "invalid" | "unreachable" | "server";
  title: string;
  detail?: string;
}

const EMAIL = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;
const ORDER: FieldName[] = ["name", "email", "password"];

const COPY = {
  "sign-in": {
    title: "Sign in",
    subtitle: "Continue to your analysis workspace.",
    submit: "Sign in",
    busy: "Signing in…",
    switchPrompt: "New to AttackCast?",
    switchLabel: "Create an account",
    switchTo: "/create-account",
    documentTitle: "Sign in · AttackCast",
  },
  create: {
    title: "Create an account",
    subtitle: "Analysts need an account to run forecasts and explore the data.",
    submit: "Create account",
    busy: "Creating account…",
    switchPrompt: "Already have an account?",
    switchLabel: "Sign in",
    switchTo: "/sign-in",
    documentTitle: "Create account · AttackCast",
  },
} as const;

const REASONS: Record<SignedOutReason, { tone: "info" | "warning"; title: string; detail?: string }> = {
  expired: {
    tone: "info",
    title: "Your session expired, so you were signed out.",
    detail: "Sign in to pick up where you left off.",
  },
  "signed-out": { tone: "info", title: "You've signed out." },
  unreachable: {
    tone: "warning",
    title: "Can't reach the AttackCast server.",
    detail: "Check that the API is running, then try again.",
  },
};

function validate(mode: AuthMode, name: string, email: string, password: string): Errors {
  const errors: Errors = {};
  if (mode === "create" && !name.trim()) errors.name = "Enter your name.";
  const trimmed = email.trim();
  if (!trimmed) errors.email = "Enter your email address.";
  else if (!EMAIL.test(trimmed)) errors.email = "Enter an email like name@example.com.";
  if (!password) {
    errors.password = mode === "create" ? "Choose a password." : "Enter your password.";
  } else if (mode === "create") {
    const unmet = passwordRules(password, trimmed).find((rule) => !rule.met);
    if (unmet) errors.password = unmet.error;
  }
  return errors;
}

function describe(error: unknown, mode: AuthMode): Failure {
  if (!(error instanceof ApiError)) {
    return { kind: "server", title: "Something went wrong.", detail: String(error) };
  }
  if (error.status === 0) {
    return {
      kind: "unreachable",
      title: "Can't reach the AttackCast server.",
      detail: "Check that the API is running, then try again.",
    };
  }
  if (error.status === 401 && mode === "sign-in") {
    return {
      kind: "credentials",
      title: "That email and password don't match.",
      detail: "Check for typos. Passwords are case-sensitive.",
    };
  }
  if (error.status === 409) {
    return { kind: "exists", title: "An account with this email already exists." };
  }
  if (error.status === 429) return { kind: "throttled", title: error.message };
  if (error.status === 422) {
    return { kind: "invalid", title: "Check your details.", detail: error.message };
  }
  return {
    kind: "server",
    title: "Something went wrong on the server.",
    detail: `Nothing was saved. Try again in a moment. (${error.message})`,
  };
}

export function AuthView({ mode, reason }: { mode: AuthMode; reason?: SignedOutReason }) {
  const { signIn, createAccount } = useAuth();
  const copy = COPY[mode];
  const card = useAsync(() => api.meta(), []);

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [revealed, setRevealed] = useState(false);
  const [attempted, setAttempted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [forgotOpen, setForgotOpen] = useState(false);
  // Why the page is showing matters on arrival, not after moving between forms.
  const [showReason, setShowReason] = useState(true);
  const shownMode = useRef(mode);

  const refs = {
    name: useRef<HTMLInputElement>(null),
    email: useRef<HTMLInputElement>(null),
    password: useRef<HTMLInputElement>(null),
  };
  const alertRef = useRef<HTMLDivElement>(null);

  const errors = attempted ? validate(mode, name, email, password) : {};

  // A fresh form per mode; the email (and name) carry over.
  useEffect(() => {
    document.title = copy.documentTitle;
    // Compared with the last mode rather than counted, so StrictMode's double
    // run of this effect in development cannot hide the reason on arrival.
    if (shownMode.current !== mode) setShowReason(false);
    shownMode.current = mode;
    setPassword("");
    setRevealed(false);
    setAttempted(false);
    setFailure(null);
    setForgotOpen(false);
    // Focus the first empty field, except on touch screens, where focusing
    // would raise the keyboard over the page before anyone has read it.
    if (window.matchMedia("(pointer: coarse)").matches) return;
    const fields: FieldName[] = mode === "create" ? ORDER : ["email", "password"];
    const values = { name, email, password: "" };
    const first = fields.find((field) => !values[field].trim()) ?? "password";
    refs[first].current?.focus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  useEffect(() => {
    if (!failure) return;
    if (failure.kind === "credentials") refs.password.current?.focus();
    else alertRef.current?.focus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [failure]);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (busy) return;
    setAttempted(true);
    const found = validate(mode, name, email, password);
    const firstInvalid = ORDER.find((field) => found[field]);
    if (firstInvalid) {
      setFailure(null);
      refs[firstInvalid].current?.focus();
      return;
    }
    setBusy(true);
    setFailure(null);
    setRevealed(false);
    try {
      if (mode === "sign-in") await signIn(email.trim(), password);
      else await createAccount(name.trim(), email.trim(), password);
    } catch (error) {
      const next = describe(error, mode);
      if (next.kind === "credentials") {
        // A cleared field is the invitation to retype, not a validation error.
        setPassword("");
        setAttempted(false);
      }
      setFailure(next);
      setBusy(false);
    }
  }

  const banner = !failure && showReason && reason ? REASONS[reason] : null;

  return (
    <div className="relative min-h-dvh bg-plane lg:grid lg:grid-cols-12">
      <div className="absolute top-4 right-4 z-10 sm:right-6">
        <ThemeToggle />
      </div>

      <div className="flex min-h-dvh flex-col lg:col-span-5">
        <header className="px-5 py-4 sm:px-8">
          <Brand />
        </header>

        <main id="main" className="flex flex-1 flex-col items-center justify-center px-5 pt-4 pb-12 sm:px-8">
          <div className="w-full max-w-[400px]">
            <div className="sm:rounded-xl sm:border sm:border-hairline sm:bg-surface sm:p-8 sm:shadow-[0_1px_2px_rgb(0_0_0/0.04),0_8px_24px_-12px_rgb(0_0_0/0.08)]">
              <h1 id="auth-title" className="text-[22px] font-semibold tracking-tight text-ink">
                {copy.title}
              </h1>
              <p className="mt-1 text-[13px] text-ink-secondary">{copy.subtitle}</p>

              {failure && (
                <div ref={alertRef} tabIndex={-1} className="mt-5 outline-none">
                  <Callout
                    tone={failure.kind === "throttled" ? "warning" : "critical"}
                    title={failure.title}
                    role="alert"
                  >
                    {failure.detail && <p>{failure.detail}</p>}
                    {failure.kind === "exists" && (
                      <button
                        type="button"
                        onClick={() => navigate("/sign-in")}
                        className="mt-1 font-medium text-accent underline underline-offset-2"
                      >
                        Sign in instead
                      </button>
                    )}
                  </Callout>
                </div>
              )}
              {banner && (
                <Callout tone={banner.tone} title={banner.title} className="mt-5">
                  {banner.detail && <p>{banner.detail}</p>}
                </Callout>
              )}

              <form
                noValidate
                onSubmit={onSubmit}
                aria-busy={busy}
                aria-labelledby="auth-title"
                className="mt-6 space-y-4"
              >
                {mode === "create" && (
                  <TextField
                    id="name"
                    label="Name"
                    value={name}
                    onChange={setName}
                    error={errors.name}
                    hint="Shown on your account menu."
                    autoComplete="name"
                    readOnly={busy}
                    inputRef={refs.name}
                  />
                )}
                <TextField
                  id="email"
                  label="Email"
                  type="email"
                  inputMode="email"
                  value={email}
                  onChange={setEmail}
                  error={errors.email}
                  hint={mode === "create" ? "Used to sign in. Nothing is ever emailed." : undefined}
                  autoComplete={mode === "create" ? "email" : "username"}
                  readOnly={busy}
                  inputRef={refs.email}
                />
                <PasswordField
                  id="password"
                  label="Password"
                  value={password}
                  onChange={setPassword}
                  error={errors.password}
                  autoComplete={mode === "create" ? "new-password" : "current-password"}
                  readOnly={busy}
                  inputRef={refs.password}
                  revealed={revealed}
                  onRevealedChange={setRevealed}
                  rules={mode === "create" ? passwordRules(password, email) : undefined}
                  labelAside={
                    mode === "sign-in" && (
                      <button
                        type="button"
                        onClick={() => setForgotOpen((open) => !open)}
                        aria-expanded={forgotOpen}
                        aria-controls="forgot-password"
                        className="text-[12px] text-ink-secondary underline decoration-hairline underline-offset-2 hover:text-ink"
                      >
                        Forgot password?
                      </button>
                    )
                  }
                />
                {mode === "sign-in" && forgotOpen && (
                  <div
                    id="forgot-password"
                    className="rounded-lg border border-hairline bg-plane px-3.5 py-3 text-[12px] leading-relaxed text-ink-secondary"
                  >
                    Accounts live on this AttackCast server, so there is no reset email. Whoever
                    runs the server can set a new password with:
                    <code className="mt-1.5 block font-mono text-[11px] break-words text-ink">
                      python src/serve/accounts.py reset-password {email.trim() || "you@example.com"}
                    </code>
                  </div>
                )}

                <button
                  type="submit"
                  aria-disabled={busy}
                  className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-accent px-4 text-[14px] font-medium text-accent-ink transition-colors hover:bg-accent-hover aria-disabled:cursor-progress"
                >
                  {busy && <Loader2 aria-hidden className="size-4 motion-safe:animate-spin" />}
                  {busy ? copy.busy : copy.submit}
                </button>
              </form>

              {mode === "create" && (
                <p className="mt-4 text-[12px] leading-snug text-ink-muted">
                  New accounts start as analysts. An administrator can grant reviewer access.
                </p>
              )}
            </div>

            <p className="mt-5 text-center text-[13px] text-ink-secondary">
              {copy.switchPrompt}{" "}
              <a
                href={copy.switchTo}
                onClick={(event) => {
                  event.preventDefault();
                  navigate(copy.switchTo);
                }}
                className="font-medium text-accent underline-offset-2 hover:underline"
              >
                {copy.switchLabel}
              </a>
            </p>
            <p className="mt-3 flex items-center justify-center gap-1.5 text-[12px] text-ink-muted">
              <LockKeyhole aria-hidden className="size-3" />
              Your account is stored only on this AttackCast server.
            </p>

            <details className="group mt-8 border-t border-hairline pt-4 lg:hidden">
              <summary className="flex cursor-pointer list-none items-center justify-between text-[13px] font-medium text-ink [&::-webkit-details-marker]:hidden">
                About AttackCast
                <ChevronDown
                  aria-hidden
                  className="size-4 text-ink-muted transition-transform group-open:rotate-180"
                />
              </summary>
              <div className="mt-3 space-y-5">
                <Description card={card.data} />
                <Facts card={card.data} loading={card.loading} />
                <Provenance />
              </div>
            </details>
          </div>
        </main>
      </div>

      <aside
        aria-label="About AttackCast"
        className="hidden border-l border-hairline bg-surface lg:col-span-7 lg:block"
      >
        <AboutPanel card={card.data} loading={card.loading} />
      </aside>
    </div>
  );
}
