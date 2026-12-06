import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError, UNAUTHORISED_EVENT, api } from "./api";
import { clearDrafts } from "./session";
import type { Account } from "./types";

/**
 * Who is signed in, held in one place.
 *
 * The session itself is an HttpOnly cookie the browser sends on its own; the
 * client never sees or stores the token. On load the provider asks the API who
 * the cookie belongs to, and afterwards it listens for the API client's
 * "unauthorised" event, which means the session ended while the app was open.
 */

/** Why the sign-in page is showing, so it can say so. */
export type SignedOutReason = "expired" | "signed-out" | "unreachable";

export type AuthState =
  | { status: "loading" }
  | { status: "signed-out"; reason?: SignedOutReason }
  | { status: "signed-in"; account: Account };

interface AuthValue {
  state: AuthState;
  signIn: (email: string, password: string) => Promise<void>;
  createAccount: (name: string, email: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>({ status: "loading" });

  useEffect(() => {
    let active = true;
    api.auth
      .me()
      .then((account) => active && setState({ status: "signed-in", account }))
      .catch((error: unknown) => {
        if (!active) return;
        const unreachable = error instanceof ApiError && error.status === 0;
        setState({ status: "signed-out", reason: unreachable ? "unreachable" : undefined });
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const expire = () =>
      setState((current) =>
        current.status === "signed-in" ? { status: "signed-out", reason: "expired" } : current,
      );
    window.addEventListener(UNAUTHORISED_EVENT, expire);
    return () => window.removeEventListener(UNAUTHORISED_EVENT, expire);
  }, []);

  const value = useMemo<AuthValue>(
    () => ({
      state,
      signIn: async (email, password) => {
        const account = await api.auth.signIn(email, password);
        setState({ status: "signed-in", account });
      },
      createAccount: async (name, email, password) => {
        const account = await api.auth.createAccount(name, email, password);
        setState({ status: "signed-in", account });
      },
      signOut: async () => {
        try {
          await api.auth.signOut();
        } finally {
          clearDrafts();
          setState({ status: "signed-out", reason: "signed-out" });
        }
      },
    }),
    [state],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const value = useContext(AuthContext);
  if (!value) throw new Error("useAuth must be used inside <AuthProvider>");
  return value;
}
