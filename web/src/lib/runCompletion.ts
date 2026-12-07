export function watchRunCompletion<T extends { status: string }>(
  readRecord: () => Promise<T>,
  onComplete: (record: T) => void | Promise<void>,
  onError: (error: unknown) => void,
  intervalMs = 5_000,
) {
  let stopped = false;
  let checking = false;
  let pendingRecheck = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const stop = () => {
    stopped = true;
    pendingRecheck = false;
    clearTimeout(timer);
  };

  const check = async () => {
    if (stopped) return;
    if (checking) {
      pendingRecheck = true;
      return;
    }
    clearTimeout(timer);
    checking = true;
    pendingRecheck = false;
    try {
      const record = await readRecord();
      if (stopped) return;
      if (!["queued", "running", "cancelling", "waiting_approval"].includes(record.status)) {
        await onComplete(record);
        stop();
      }
    } catch (error) {
      if (!stopped) onError(error);
    } finally {
      checking = false;
      if (!stopped) {
        if (pendingRecheck) {
          pendingRecheck = false;
          void check();
        } else {
          timer = setTimeout(() => void check(), intervalMs);
        }
      }
    }
  };

  // SSE stays the primary channel; this also recovers silent or interrupted streams.
  timer = setTimeout(() => void check(), intervalMs);
  return { check: () => void check(), stop };
}
