import { useState, type ReactNode, type Ref } from "react";
import { ArrowBigUp, Check, CircleAlert, Eye, EyeOff } from "lucide-react";
import type { PasswordRule } from "../../lib/passwordRules";
import { cn } from "../../lib/utils";

/**
 * Form fields for the sign-in and create-account pages.
 *
 * Labels sit above the field and are always visible; placeholders are never a
 * substitute. Help text and errors are tied to the input with
 * aria-describedby, and an invalid field is marked with aria-invalid as well as
 * a red border and an icon, so the state never depends on colour alone.
 */

interface FieldProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  hint?: ReactNode;
  labelAside?: ReactNode;
  readOnly?: boolean;
  inputRef?: Ref<HTMLInputElement>;
  type?: "text" | "email";
  autoComplete: string;
  inputMode?: "text" | "email";
}

const INPUT =
  "ac-field h-10 w-full rounded-lg border bg-raised px-3 text-[14px] text-ink " +
  "transition-colors placeholder:text-ink-muted read-only:opacity-70 " +
  "focus-visible:border-accent";

function Message({ id, error, hint }: { id: string; error?: string; hint?: ReactNode }) {
  if (error) {
    return (
      <p id={id} className="mt-1.5 flex gap-1.5 text-[12px] leading-snug text-critical">
        <CircleAlert aria-hidden className="mt-px size-3.5 shrink-0" />
        <span>{error}</span>
      </p>
    );
  }
  if (!hint) return null;
  return (
    <p id={id} className="mt-1.5 text-[12px] leading-snug text-ink-muted">
      {hint}
    </p>
  );
}

function Label({ id, label, aside }: { id: string; label: string; aside?: ReactNode }) {
  return (
    <div className="mb-1.5 flex items-baseline justify-between gap-3">
      <label htmlFor={id} className="text-[13px] font-medium text-ink">
        {label}
      </label>
      {aside}
    </div>
  );
}

export function TextField({
  id,
  label,
  value,
  onChange,
  error,
  hint,
  labelAside,
  readOnly,
  inputRef,
  type = "text",
  autoComplete,
  inputMode,
}: FieldProps) {
  const messageId = `${id}-message`;
  const isEmail = type === "email";
  return (
    <div>
      <Label id={id} label={label} aside={labelAside} />
      <input
        ref={inputRef}
        id={id}
        name={id}
        type={type}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        readOnly={readOnly}
        autoComplete={autoComplete}
        inputMode={inputMode}
        autoCapitalize={isEmail ? "none" : undefined}
        spellCheck={isEmail ? false : undefined}
        aria-invalid={error ? true : undefined}
        aria-describedby={error || hint ? messageId : undefined}
        className={cn(INPUT, error ? "border-critical" : "border-hairline")}
      />
      <Message id={messageId} error={error} hint={hint} />
    </div>
  );
}

export function PasswordField({
  id,
  label,
  value,
  onChange,
  error,
  labelAside,
  readOnly,
  inputRef,
  autoComplete,
  rules,
  revealed,
  onRevealedChange,
}: Omit<FieldProps, "type" | "inputMode" | "hint"> & {
  rules?: PasswordRule[];
  revealed: boolean;
  onRevealedChange: (revealed: boolean) => void;
}) {
  const [capsLock, setCapsLock] = useState(false);
  const messageId = `${id}-message`;
  const rulesId = `${id}-rules`;
  const describedBy = [error && messageId, rules && rulesId].filter(Boolean).join(" ");
  const readCapsLock = (event: React.KeyboardEvent<HTMLInputElement>) =>
    setCapsLock(event.getModifierState("CapsLock"));

  return (
    <div>
      <Label id={id} label={label} aside={labelAside} />
      <div className="relative">
        <input
          ref={inputRef}
          id={id}
          name={id}
          type={revealed ? "text" : "password"}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={readCapsLock}
          onKeyUp={readCapsLock}
          onBlur={() => setCapsLock(false)}
          readOnly={readOnly}
          autoComplete={autoComplete}
          autoCapitalize="none"
          spellCheck={false}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy || undefined}
          className={cn(INPUT, "pr-11", error ? "border-critical" : "border-hairline")}
        />
        <button
          type="button"
          onClick={() => onRevealedChange(!revealed)}
          aria-pressed={revealed}
          aria-label={revealed ? "Hide password" : "Show password"}
          title={revealed ? "Hide password" : "Show password"}
          className="absolute inset-y-0 right-0 grid w-10 place-items-center rounded-r-lg text-ink-muted hover:text-ink"
        >
          {revealed ? (
            <EyeOff aria-hidden className="size-4" />
          ) : (
            <Eye aria-hidden className="size-4" />
          )}
        </button>
      </div>
      <p aria-live="polite" className="empty:hidden">
        {capsLock && (
          <span className="mt-1.5 flex items-center gap-1.5 text-[12px] text-ink-secondary">
            <ArrowBigUp aria-hidden className="size-3.5" />
            Caps Lock is on
          </span>
        )}
      </p>
      <Message id={messageId} error={error} />
      {rules && <PasswordRules id={rulesId} rules={rules} />}
    </div>
  );
}

function PasswordRules({ id, rules }: { id: string; rules: PasswordRule[] }) {
  return (
    <ul id={id} aria-label="Password requirements" className="mt-2.5 space-y-1">
      {rules.map((rule) => (
        <li
          key={rule.id}
          className={cn(
            "flex items-center gap-2 text-[12px] transition-colors",
            rule.met ? "text-ink" : "text-ink-muted",
          )}
        >
          <span
            aria-hidden
            className={cn(
              "grid size-3.5 shrink-0 place-items-center rounded-full border transition-colors",
              rule.met ? "border-accent bg-accent text-accent-ink" : "border-axis",
            )}
          >
            {rule.met && <Check className="size-2.5" strokeWidth={3} />}
          </span>
          {rule.label}
          <span className="sr-only">{rule.met ? ", met" : ", not met yet"}</span>
        </li>
      ))}
    </ul>
  );
}
