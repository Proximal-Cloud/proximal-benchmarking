// Request gate for useLoad. A newer start() retires every earlier ticket, so a
// response for run A cannot land after the reader has switched to run B.

export function createRequestGate() {
  let current = 0;
  return {
    start() {
      const id = ++current;
      return { id, isCurrent: () => id === current };
    },
  };
}

export async function runGuarded(gate, get, url, { signal } = {}) {
  const ticket = gate.start();
  try {
    const data = await get(url, { signal });
    if (!ticket.isCurrent()) return { stale: true };
    return { data };
  } catch (error) {
    if (!ticket.isCurrent() || error?.name === "AbortError") return { stale: true };
    return { error };
  }
}

// url: drop whatever the previous address loaded. stale: ignore that response.
export function nextLoadState(state, event) {
  if (event.type === "url") return { url: event.url || "", data: null, error: null, loading: Boolean(event.url) };
  if (event.stale) return state;
  if (event.error) return { ...state, error: event.error, loading: false };
  return { ...state, data: event.data, error: null, loading: false };
}

// What a page is handed for the address it is showing now. React renders once with the new
// address before the effect that clears the state runs; in that render the state still holds
// the previous address's data, so it is hidden here rather than shown under the new run's name.
export function viewFor(state, url) {
  const key = url || "";
  if (state.url === key) return state;
  return { url: key, data: null, error: null, loading: Boolean(key) };
}
