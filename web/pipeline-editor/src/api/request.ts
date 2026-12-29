// 超时覆盖响应体读取。写入超时后由调用方刷新状态，不能自动重放。
export class RequestTimeout extends Error {
  constructor() { super('请求超时，请刷新确认当前状态'); }
}

export async function fetchText(url: string, init: RequestInit, timeoutMs: number) {
  const controller = new AbortController();
  const parent = init.signal;
  const cancel = () => controller.abort();
  if (parent?.aborted) cancel();
  else parent?.addEventListener('abort', cancel, { once: true });
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        reject(new RequestTimeout());
        controller.abort();
      }, timeoutMs);
    });
    const request = async () => {
      const res = await fetch(url, { ...init, signal: controller.signal });
      return { res, text: await res.text() };
    };
    return await Promise.race([request(), timeout]);
  } finally {
    clearTimeout(timer);
    parent?.removeEventListener('abort', cancel);
  }
}

// 以请求完成为下一次计时的起点，慢响应也有机会更新界面。
export function startPolling(load: () => Promise<void>, interval: number, immediate = true) {
  let stopped = false;
  let pending = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const schedule = () => {
    if (!stopped && !document.hidden) timer = setTimeout(poll, interval);
  };
  const poll = async () => {
    if (stopped || pending || document.hidden) return;
    pending = true;
    try {
      await load();
    } finally {
      pending = false;
      schedule();
    }
  };
  const visibility = () => {
    clearTimeout(timer);
    if (!document.hidden) void poll();
  };
  document.addEventListener('visibilitychange', visibility);
  if (immediate) void poll();
  else schedule();
  return () => {
    stopped = true;
    clearTimeout(timer);
    document.removeEventListener('visibilitychange', visibility);
  };
}

export async function forEachLimited<T>(items: T[], limit: number, task: (item: T) => Promise<void>) {
  let next = 0;
  const worker = async () => {
    while (next < items.length) await task(items[next++]);
  };
  await Promise.all(Array.from({ length: Math.min(items.length, limit) }, worker));
}
