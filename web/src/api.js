export const api = {
  async get(url, { signal } = {}) {
    const response = await fetch(url, { signal, credentials: "same-origin", redirect: "error" });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      const error = new Error(data?.detail || "Unable to load results. Refresh to sign in again.");
      error.status = response.status;
      throw error;
    }
    return data;
  },
};
