import { api } from "../lib/api";
import { useAsync } from "../lib/useAsync";
import { navigate } from "../lib/router";
import { writeDraft } from "../lib/session";
import { ErrorState, LoadingState } from "../components/states/States";

export function SubmissionsView() {
  const history = useAsync(api.mySubmissions);
  return (
    <section className="space-y-4">
      <a href="/" className="text-sm underline">Back to Forecast</a>
      <h1 className="text-xl font-semibold">My submissions</h1>
      {history.loading && <LoadingState label="Loading observations" />}
      {history.error != null && <ErrorState error={history.error} />}
      {history.data?.length === 0 && <p>No observations saved yet.</p>}
      <ul className="space-y-3">
        {history.data?.map((entry) => (
          <li key={entry.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-hairline bg-surface p-4">
            <div className="min-w-0">
              <p className="break-words font-medium">{entry.observed.join(" → ")}</p>
              <p className="text-sm text-ink-secondary">
                {new Date(entry.created_at).toLocaleString()} · {entry.next_technique ? `Reported outcome · ${entry.next_technique}` : "Observation saved"}
                {entry.training_opt_in && " · Training permission granted"}
              </p>
            </div>
            <button className="rounded-md border border-hairline px-3 py-2 text-sm" onClick={() => {
              writeDraft("observed", entry.observed);
              navigate("/");
            }}>Open in Forecast</button>
          </li>
        ))}
      </ul>
    </section>
  );
}
