import { useRef, useState } from "react";
import { api } from "../../lib/api";
import type { CatalogueEntry, ObservationSubmission } from "../../lib/types";

const buttonStyle = "rounded-md border border-hairline px-3 py-1.5 text-sm disabled:opacity-50";

export function SubmitObservations({ observed, catalogue }: {
  observed: string[];
  catalogue: CatalogueEntry[];
}) {
  const [draft, setDraft] = useState<ObservationSubmission | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const trigger = useRef<HTMLButtonElement>(null);

  async function save(submission: ObservationSubmission) {
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      await api.submitObservations(submission);
      closeForm();
      setStatus(submission.next_technique ? "Outcome recorded." : "Observation saved.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not submit observations.");
    } finally {
      setSaving(false);
    }
  }

  function closeForm() {
    setDraft(null);
    trigger.current?.focus();
  }

  return (
    <div className="mt-4 space-y-3 border-t border-hairline pt-3">
      <p className="text-sm text-ink-secondary">
        Predictions update as you edit. Your selections go to AttackCast for prediction. This browser tab keeps a draft.
      </p>
      <div className="flex flex-wrap gap-2">
        <button ref={trigger} type="button" className={buttonStyle} aria-expanded={draft !== null}
          disabled={!observed.length || observed.length > 32}
          onClick={() => {
            if (draft) {
              if (!saving) closeForm();
              return;
            }
            setStatus("");
            setError("");
            setDraft({ id: crypto.randomUUID(), observed: [...observed], next_technique: null, evidence: null, training_opt_in: true });
          }}>
          Save observation…
        </button>
        <a href="/submissions" className={buttonStyle}>My submissions</a>
      </div>
      <p role="status" className="empty:hidden text-sm">{status}</p>

      {draft && (
        <form className="space-y-3 rounded-md border border-hairline p-3" onSubmit={(event) => {
          event.preventDefault();
          void save(draft);
        }}>
          <p className="text-sm">Observed sequence</p>
          <p className="break-words text-sm font-medium">{draft.observed.join(" → ")}</p>
          <p className="text-sm text-ink-secondary">
            Saving adds this sequence and the details below to your personal history.
          </p>
          <label className="block space-y-1 text-sm">
            <span>What happened next? (optional)</span>
            <select className="block w-full rounded-md border border-hairline bg-plane p-2"
              disabled={saving} value={draft.next_technique ?? ""}
              onChange={(event) => setDraft({
                ...draft, id: crypto.randomUUID(), next_technique: event.target.value || null,
              })}>
              <option value="">Unknown</option>
              {catalogue.map(({ technique, name }) => (
                <option key={technique} value={technique}>{name ? `${technique} · ${name}` : technique}</option>
              ))}
            </select>
          </label>
          <label className="block space-y-1 text-sm">
            <span>Evidence reference (optional)</span>
            <input className="block w-full rounded-md border border-hairline bg-plane p-2"
              disabled={saving} maxLength={500} value={draft.evidence ?? ""} placeholder="For example, an incident record ID"
              onChange={(event) => setDraft({
                ...draft, id: crypto.randomUUID(), evidence: event.target.value || null,
              })} />
          </label>
          <p className="text-sm text-ink-secondary">
            By saving, you allow AttackCast to use this observation to improve future predictions.
          </p>
          {error && <p role="alert" className="text-sm">{error}</p>}
          <div className="flex flex-wrap gap-2">
            <button type="submit" className={buttonStyle} disabled={saving}>
              {saving ? "Saving…" : "Save observation"}
            </button>
            <button type="button" className={buttonStyle} disabled={saving} onClick={closeForm}>Cancel</button>
          </div>
        </form>
      )}

    </div>
  );
}
