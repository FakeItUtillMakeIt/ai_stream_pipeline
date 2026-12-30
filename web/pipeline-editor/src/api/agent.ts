import { fetchText, RequestTimeout } from './request';
import type { ApiSettings } from './client';

// ===== Agent API 契约（与 agent 服务 / C++ /agent 代理对齐）=====

export interface AgentContext {
  view: string;
  pipeline_id?: string;
  alert_uid?: string;
}

export interface AgentChatRequest {
  session_id?: string;
  message: string;
  context: AgentContext;
}

export interface AgentLink {
  label: string;
  href: string;
}

export interface AgentCard {
  type: string;
  title?: string;
  data?: unknown;
  actions?: AgentLink[];
}

export interface AgentPendingAction {
  action_id: string;
  tool: string;
  target: string;
  title: string;
  detail: string;
  /** 过期时间（epoch 毫秒）。 */
  expires_at: number;
}

export interface AgentTrace {
  tool: string;
  status: string;
  ms: number;
  error?: string;
}

export interface AgentChatResponse {
  session_id: string;
  request_id?: string;
  reply: string;
  cards: AgentCard[];
  pending_action?: AgentPendingAction | null;
  trace?: AgentTrace[];
  usage?: Record<string, number>;
}

export interface AgentConfirmResponse {
  ok: boolean;
  card: AgentCard;
  message: string;
}

export interface AgentHealth {
  ok: boolean;
  version: string;
  enabled: boolean;
  backend: string;
  llm: string;
  model: string;
  tool_calling: boolean | null;
  tool_error?: string;
}

/** 可直接展示给用户的安全错误；code 用于 errorText() 映射。 */
export class AgentRequestError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId?: string;

  constructor(code: string, message: string, status = 0, requestId?: string) {
    super(message || '助手请求失败');
    this.name = 'AgentRequestError';
    this.code = code || 'unknown';
    this.status = status;
    this.requestId = requestId;
    // 兼容部分编译目标下 extends Error 的原型链。
    Object.setPrototypeOf(this, AgentRequestError.prototype);
  }
}

// ===== 内部工具 =====

type JsonObject = Record<string, unknown>;

interface RawResponse {
  status: number;
  body: unknown;
}

function isRecord(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isAbortError(err: unknown): boolean {
  return isRecord(err) && err.name === 'AbortError';
}

function agentUrl(settings: ApiSettings, path: string): string {
  const base = (settings?.baseUrl || '').replace(/\/+$/, '');
  return `${base}/agent${path}`;
}

function requestHeaders(settings: ApiSettings, hasBody: boolean): Record<string, string> {
  const headers: Record<string, string> = {
    // 约束：所有 /agent 请求都带 Bearer；空 token 也保留头，由后端判定角色。
    Authorization: `Bearer ${settings?.token || ''}`,
  };
  if (hasBody) headers['Content-Type'] = 'application/json';
  return headers;
}

const STATUS_CODES: Record<number, string> = {
  400: 'invalid_request',
  401: 'unauthorized',
  403: 'forbidden',
  404: 'not_found',
  409: 'conflict',
  413: 'payload_too_large',
  429: 'rate_limited',
  502: 'model_error',
  503: 'unavailable',
};

const STATUS_MESSAGES: Record<number, string> = {
  400: '请求内容不合法',
  401: '登录已失效，请重新登录',
  403: '没有权限执行该操作',
  404: '请求的资源不存在',
  409: '操作状态已变化，请刷新后重试',
  413: '请求内容过大',
  429: '请求过于频繁，请稍后重试',
  502: '模型服务暂时不可用',
  503: '助手服务暂时不可用',
};

function statusError(status: number, requestId?: string): AgentRequestError {
  return new AgentRequestError(
    STATUS_CODES[status] || 'http_error',
    STATUS_MESSAGES[status] || '助手请求失败，请稍后重试',
    status,
    requestId,
  );
}

function errorFromBody(status: number, body: unknown, requestId?: string): AgentRequestError {
  let code = '';
  let message = '';
  if (isRecord(body)) {
    const raw = body.error;
    if (typeof raw === 'string') {
      message = raw;
    } else if (isRecord(raw)) {
      if (typeof raw.code === 'string') code = raw.code;
      if (typeof raw.message === 'string') message = raw.message;
    }
  }
  return new AgentRequestError(
    code || STATUS_CODES[status] || 'http_error',
    message || STATUS_MESSAGES[status] || '助手请求失败，请稍后重试',
    status,
    requestId,
  );
}

function isErrorEnvelope(body: unknown): boolean {
  return isRecord(body) && body.error !== undefined && body.ok === undefined;
}

async function call(
  settings: ApiSettings,
  method: 'GET' | 'POST',
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<RawResponse> {
  let res: Response;
  let text: string;
  try {
    // Health can include a 2s backend check followed by a 10s model probe.
    ({ res, text } = await fetchText(agentUrl(settings, path), {
      method,
      headers: requestHeaders(settings, body !== undefined),
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    }, method === 'GET' ? 15000 : 60000));
  } catch (err) {
    if (isAbortError(err)) throw err;
    if (err instanceof RequestTimeout) throw new AgentRequestError('request_timeout', err.message, 0);
    throw new AgentRequestError('network_error', '无法连接助手服务', 0);
  }

  const requestId = res.headers?.get?.('x-request-id') || undefined;
  let parsed: unknown;
  if (text.trim()) {
    try {
      parsed = JSON.parse(text);
    } catch {
      if (!res.ok) throw statusError(res.status, requestId);
      throw new AgentRequestError('bad_response', '助手返回的内容无法解析', res.status, requestId);
    }
  }

  if (!res.ok) {
    if (parsed !== undefined) throw errorFromBody(res.status, parsed, requestId);
    throw statusError(res.status, requestId);
  }
  if (parsed === undefined) {
    throw new AgentRequestError('bad_response', '助手返回了空响应', res.status, requestId);
  }
  if (isErrorEnvelope(parsed)) throw errorFromBody(res.status, parsed, requestId);
  return { status: res.status, body: parsed };
}

// ===== 响应规范化：后端字段缺失/异常时不把坏数据带进 UI =====

function normalizeHealth(body: unknown): AgentHealth | null {
  if (!isRecord(body) || typeof body.ok !== 'boolean') return null;
  return {
    ok: body.ok,
    version: typeof body.version === 'string' ? body.version : '',
    enabled: body.enabled === true,
    backend: typeof body.backend === 'string' ? body.backend : 'unknown',
    llm: typeof body.llm === 'string' ? body.llm : 'unknown',
    model: typeof body.model === 'string' ? body.model : '',
    tool_calling: typeof body.tool_calling === 'boolean' ? body.tool_calling : null,
    tool_error: typeof body.tool_error === 'string' ? body.tool_error : undefined,
  };
}

function normalizeLink(value: unknown): AgentLink | null {
  if (!isRecord(value)) return null;
  if (typeof value.label !== 'string' || typeof value.href !== 'string') return null;
  if (!value.label || !value.href) return null;
  return { label: value.label, href: value.href };
}

function normalizeCard(value: unknown): AgentCard | null {
  if (!isRecord(value) || typeof value.type !== 'string' || !value.type) return null;
  const card: AgentCard = { type: value.type };
  if (typeof value.title === 'string') card.title = value.title;
  if ('data' in value) card.data = value.data;
  if (Array.isArray(value.actions)) {
    const actions = value.actions
      .map((it) => normalizeLink(it))
      .filter((it): it is AgentLink => it !== null);
    if (actions.length > 0) card.actions = actions;
  }
  return card;
}

export function normalizeCards(value: unknown): AgentCard[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((it) => normalizeCard(it))
    .filter((it): it is AgentCard => it !== null);
}

function normalizePending(value: unknown): AgentPendingAction | null {
  if (!isRecord(value)) return null;
  const { action_id, tool, target, title, detail, expires_at } = value;
  if (typeof action_id !== 'string' || !action_id) return null;
  if (typeof tool !== 'string' || typeof target !== 'string') return null;
  if (typeof title !== 'string' || typeof detail !== 'string') return null;
  if (typeof expires_at !== 'number' || !Number.isFinite(expires_at)) return null;
  return { action_id, tool, target, title, detail, expires_at };
}

export function normalizeTrace(value: unknown): AgentTrace[] {
  if (!Array.isArray(value)) return [];
  const out: AgentTrace[] = [];
  for (const item of value) {
    if (!isRecord(item)) continue;
    if (typeof item.tool !== 'string' || typeof item.status !== 'string') continue;
    if (typeof item.ms !== 'number' || !Number.isFinite(item.ms)) continue;
    const entry: AgentTrace = { tool: item.tool, status: item.status, ms: item.ms };
    if (typeof item.error === 'string') entry.error = item.error;
    out.push(entry);
  }
  return out;
}

function normalizeUsage(value: unknown): Record<string, number> {
  if (!isRecord(value)) return {};
  const out: Record<string, number> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw === 'number' && Number.isFinite(raw)) out[key] = raw;
  }
  return out;
}

function normalizeChat(body: unknown, status: number): AgentChatResponse {
  if (!isRecord(body)) {
    throw new AgentRequestError('bad_response', '助手返回的内容无法识别', status);
  }
  if (typeof body.session_id !== 'string' || !body.session_id) {
    throw new AgentRequestError('bad_response', '助手返回的会话无效', status);
  }
  if (typeof body.reply !== 'string') {
    throw new AgentRequestError('bad_response', '助手返回的回复无效', status);
  }
  const response: AgentChatResponse = {
    session_id: body.session_id,
    reply: body.reply,
    cards: normalizeCards(body.cards),
    pending_action: normalizePending(body.pending_action),
    trace: normalizeTrace(body.trace),
    usage: normalizeUsage(body.usage),
  };
  if (typeof body.request_id === 'string') response.request_id = body.request_id;
  return response;
}

function normalizeConfirm(body: unknown, status: number): AgentConfirmResponse {
  if (!isRecord(body) || typeof body.ok !== 'boolean') {
    throw new AgentRequestError('bad_response', '助手返回的确认结果无效', status);
  }
  const card = normalizeCard(body.card);
  if (!card) {
    throw new AgentRequestError('bad_response', '助手返回的确认卡片无效', status);
  }
  return {
    ok: body.ok,
    card,
    message: typeof body.message === 'string' ? body.message : '',
  };
}

// ===== 公开 API =====

async function health(settings: ApiSettings, signal?: AbortSignal): Promise<AgentHealth> {
  const raw = await call(settings, 'GET', '/health', undefined, signal);
  const result = normalizeHealth(raw.body);
  if (!result) throw new AgentRequestError('bad_response', '健康检查响应无效', raw.status);
  return result;
}

async function chat(
  settings: ApiSettings,
  req: AgentChatRequest,
  signal?: AbortSignal,
): Promise<AgentChatResponse> {
  const raw = await call(settings, 'POST', '/chat', req, signal);
  return normalizeChat(raw.body, raw.status);
}

async function confirm(
  settings: ApiSettings,
  sessionId: string,
  actionId: string,
  approve: boolean,
): Promise<AgentConfirmResponse> {
  const raw = await call(settings, 'POST', '/confirm', {
    session_id: sessionId,
    action_id: actionId,
    approve,
  });
  return normalizeConfirm(raw.body, raw.status);
}

export const agentApi = {
  health,
  chat,
  confirm,
};
