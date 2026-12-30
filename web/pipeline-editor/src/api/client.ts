import { fetchText } from './request';
import { PipelineDoc } from '../types';

export interface ApiSettings {
  baseUrl: string;   // 同源默认 '' → 相对路径；dev 走 vite 代理
  token: string;     // AI_STREAM_API_TOKEN（可选）
}

function headers(s: ApiSettings): Record<string, string> {
  const h: Record<string, string> = { 'Content-Type': 'application/json' };
  if (s.token) h['Authorization'] = 'Bearer ' + s.token;
  return h;
}

async function req(s: ApiSettings, method: string, path: string, body?: unknown, timeoutMs = method === 'GET' ? 15000 : 90000) {
  const url = s.baseUrl + path;
  const { res, text } = await fetchText(url, {
    method,
    headers: headers(s),
    body: body !== undefined ? JSON.stringify(body) : undefined,
  }, timeoutMs);
  let json: any = null;
  try { json = text ? JSON.parse(text) : null; } catch { /* 非 JSON */ }
  return { ok: res.ok, status: res.status, json, text };
}

export interface Versions { expected_revision?: string; expected_draft_revision?: string }
export class ConfigConflict extends Error {}
export function editVersions(data: any): Versions {
  return { expected_revision: data.config_revision, expected_draft_revision: data.draft_revision };
}

export function recoveryNotice(data: any) {
  const state = data?.recovery;
  if (state?.failed) return {
    label: `启动恢复失败 ${state.failed} 项`,
    detail: '历史管道恢复失败，统计包含已停止的管道。实时连接状态请查看设备列表。请检查服务启动日志中的 [Recover] 记录和对应配置。',
  };
  if (state?.status === 'starting') return {
    label: '启动恢复中',
    detail: '服务正在加载上次保存的管道配置。',
  };
  return null;
}

export interface PipelineInfo { config_revision?: string; id: string; running: boolean; state: string; play_url: string; evidence_dirs: string[]; evidence_dir_kinds: string[]; last_error?: string; }

// whoami 结果 → 界面角色。5xx/status 0 说明后端不可达（dev 代理在后端没启动时
// 就返回 500），此时保留研发界面做离线编辑；只有真实的鉴权响应才判定未授权。
export function resolveWhoami(r: { ok: boolean; status: number; json: any }): {
  role: 'dev' | 'impl' | 'anon'; authEnabled: boolean;
} {
  if (r.status === 0 || r.status >= 500) return { role: 'dev', authEnabled: false };
  const role = r.ok && r.json?.role ? r.json.role : 'anon';
  return { role, authEnabled: !!(r.ok && r.json?.auth_enabled) };
}

// 导航栏、实施台和管道详情可能同时请求同一份指标。仅共享在途请求。
const metricsRequests = new Map<string, ReturnType<typeof req>>();
function getMetrics(s: ApiSettings) {
  const key = JSON.stringify([s.baseUrl, s.token]);
  const pending = metricsRequests.get(key);
  if (pending) return pending;
  const request = req(s, 'GET', '/api/v1/metrics').finally(() => metricsRequests.delete(key));
  metricsRequests.set(key, request);
  return request;
}

export const api = {
  build: (s: ApiSettings, doc: PipelineDoc, replace = false, versions?: Versions) =>
    req(s, 'POST', '/api/v1/pipeline/build', { ...doc, replace, ...versions }),
  start: (s: ApiSettings, id: string) => req(s, 'POST', '/api/v1/pipeline/start', { id }),
  stop: (s: ApiSettings, id: string) => req(s, 'POST', '/api/v1/pipeline/stop', { id }),
  del: (s: ApiSettings, id: string) => req(s, 'DELETE', '/api/v1/pipeline/delete', { id }),
  list: (s: ApiSettings) => req(s, 'GET', '/api/v1/pipeline/list'),
  status: (s: ApiSettings, id: string, timeoutMs = 15000) => req(s, 'POST', '/api/v1/pipeline/status', { id }, timeoutMs),
  saveConfig: (s: ApiSettings, doc: PipelineDoc, versions?: Versions) =>
    req(s, 'POST', '/api/v1/pipeline/save-config', { ...doc, ...versions }),
  getConfig: (s: ApiSettings, id: string, deployed = false) =>
    req(s, 'GET', '/api/v1/pipeline/get-config?id=' + encodeURIComponent(id) + '&with_revision=1' + (deployed ? '&deployed=1' : '')),
  metrics: getMetrics,
  resourceHistory: (s: ApiSettings, minutes: number) =>
    req(s, 'GET', '/api/v1/metrics/history?minutes=' + minutes),
  health: (s: ApiSettings) => req(s, 'GET', '/health'),
  evidenceList: (s: ApiSettings, pipeline: string, params: {
    limit?: number; offset?: number; category?: string; kind?: string; q?: string; from?: number; to?: number;
  } = {}) => {
    const qs = new URLSearchParams({ pipeline });
    for (const [key, value] of Object.entries(params)) {
      if (value !== undefined && value !== '') qs.set(key, String(value));
    }
    return req(s, 'GET', '/api/v1/evidence/list?' + qs.toString());
  },
  selfcheck: (s: ApiSettings, id: string) =>
    req(s, 'GET', '/api/v1/selfcheck?id=' + encodeURIComponent(id)),
  whoami: (s: ApiSettings) => req(s, 'GET', '/api/v1/whoami'),
  templates: (s: ApiSettings) => req(s, 'GET', '/api/v1/templates'),
  templateGet: (s: ApiSettings, name: string) => req(s, 'GET', '/api/v1/templates/get?name=' + encodeURIComponent(name)),
  templateSave: (s: ApiSettings, tpl: unknown) => req(s, 'POST', '/api/v1/templates/save', tpl),
  templateDelete: (s: ApiSettings, name: string) => req(s, 'POST', '/api/v1/templates/delete', { name }),
  alerts: (s: ApiSettings, params: Record<string, string | number>) =>
    req(s, 'GET', '/api/v1/alerts?' + new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]))),
  alertsAck: (s: ApiSettings, uid: string, proc: string, note = '', by = '', expected_proc?: string) =>
    req(s, 'POST', '/api/v1/alerts/ack', { uid, proc, note, by, expected_proc }, 15000),
  alertsStats: (s: ApiSettings, pipeline = '') =>
    req(s, 'GET', '/api/v1/alerts/stats?pipeline=' + encodeURIComponent(pipeline)),
  alertsRecent: (s: ApiSettings) => req(s, 'GET', '/api/v1/alerts/recent'),
  alertFileUrl: (s: ApiSettings, path: string) => s.baseUrl + '/api/v1/alerts/file?path=' + encodeURIComponent(path),
  evidenceFileUrl: (s: ApiSettings, pipeline: string, dir: number, name: string) =>
    s.baseUrl + `/api/v1/evidence/file?pipeline=${encodeURIComponent(pipeline)}&dir=${dir}&name=${encodeURIComponent(name)}`,
  logs: (s: ApiSettings, params: Record<string, string | number>) =>
    req(s, 'GET', '/api/v1/logs?' + new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]))),
  modelsList: (s: ApiSettings, category: string) =>
    req(s, 'GET', '/api/v1/models?category=' + encodeURIComponent(category)),
  // 上传必须 octet-stream：form-urlencoded 会触发 httplib 8KB 表单上限
  modelsUpload: async (s: ApiSettings, category: string, name: string, body: ArrayBuffer) => {
    const url = s.baseUrl + `/api/v1/models/upload?category=${encodeURIComponent(category)}&name=${encodeURIComponent(name)}`;
    const headers: Record<string, string> = { 'Content-Type': 'application/octet-stream' };
    if (s.token) headers['Authorization'] = 'Bearer ' + s.token;
    const { res, text } = await fetchText(url, { method: 'POST', headers, body }, 300000);
    let json: any = null;
    try { json = text ? JSON.parse(text) : null; } catch { /* 非 JSON */ }
    return { ok: res.ok, status: res.status, json, text };
  },
};

// 拉取并规范化管道列表（含 play_url / evidence 目录）
export async function listPipelines(s: ApiSettings): Promise<PipelineInfo[]> {
  const r = await api.list(s);
  // 失败必须抛出：轮询方（实施台 6s 自动同步等）据此保留旧数据，
  // 否则一次后端不可达就会用空列表把已有界面静默清空。
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const arr = r.json?.pipelines;
  if (!Array.isArray(arr)) throw new Error('管道列表响应格式异常');
  return arr.map((it: any) => ({
    id: it.id,
    running: it.running === true || deriveState(it) === 'running',
    state: deriveState(it) || (it.running ? 'running' : 'stopped'),
    config_revision: typeof it.config_revision === 'string' ? it.config_revision : undefined,
    play_url: it.play_url || '',
    evidence_dirs: Array.isArray(it.evidence_dirs) ? it.evidence_dirs : [],
    evidence_dir_kinds: Array.isArray(it.evidence_dir_kinds) ? it.evidence_dir_kinds : [],
    last_error: typeof it.last_error === 'string' ? it.last_error : '',
  }));
}

// 从 status/list 的返回项推导状态字符串。
// 同步模式只有 {running:bool}（无 state）；异步模式有 {state,running}。
export function deriveState(s: any): string {
  if (!s) return '';
  if (typeof s.state === 'string' && s.state) return s.state;
  if (typeof s.status === 'string' && s.status && s.status !== 'error') return s.status;
  if (typeof s.running === 'boolean') return s.running ? 'running' : 'stopped';
  return '';
}

// 轮询 status 直到 state 稳定或超时
export async function waitState(
  s: ApiSettings, id: string, want: string[], timeoutMs = 30000, onTick?: (st: any) => void,
): Promise<any> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const r = await api.status(s, id, deadline - Date.now());
    if (Date.now() >= deadline) break;
    if (!r.ok) throw new Error(r.json?.message || r.json?.error || `查询状态失败 (HTTP ${r.status})`);
    onTick?.(r.json);
    const st = deriveState(r.json);
    // 覆盖失败时旧实例可能仍在运行，必须先检查本次操作的错误。
    if (r.json?.last_error) throw new Error(r.json.last_error);
    if (st === 'load_failed') throw new Error('管道加载失败');
    if (want.includes(st)) return r.json;
    await new Promise((resolve) => setTimeout(resolve, Math.min(500, deadline - Date.now())));
  }
  throw new Error(`等待管道 ${id} 状态超时，请刷新确认`);
}

export async function buildPipeline(s: ApiSettings, doc: PipelineDoc, replace: boolean, versions?: Versions) {
  const r = await api.build(s, doc, replace, versions);
  if (!r.ok) {
    if (r.json?.code === 'revision_conflict') throw new ConfigConflict(r.json.error);
    if (r.status === 409) throw new Error('管道已存在或仍在处理其他请求，请刷新后重试');
    throw new Error(r.json?.detail || r.json?.error || `构建失败 (HTTP ${r.status})`);
  }
  if (r.status === 202) await waitState(s, doc.id, ['stopped']);
  return r.json?.config_revision as string | undefined;
}

export async function startPipeline(s: ApiSettings, id: string) {
  const r = await api.start(s, id);
  if (!r.ok) throw new Error(r.json?.error || `启动失败 (HTTP ${r.status})`);
  if (r.status === 202) await waitState(s, id, ['running']);
}

export async function stopPipeline(s: ApiSettings, id: string) {
  const r = await api.stop(s, id);
  if (!r.ok) throw new Error(r.json?.error || `停止失败 (HTTP ${r.status})`);
  if (r.status === 202) await waitState(s, id, ['stopped']);
}
