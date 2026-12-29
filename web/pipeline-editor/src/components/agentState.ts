import type { AgentContext, AgentHealth, AgentPendingAction } from '../api/agent';

// ===== 纯 UI 状态辅助（无 React / 无 DOM 依赖，便于 node 单测）=====

export type AgentConfirmStatus =
  | 'pending'
  | 'confirmed'
  | 'cancelled'
  | 'expired'
  | 'failed';

/** 确认卡的本前端状态；pending 表示等待用户点击。 */
export interface AgentUiState {
  status: AgentConfirmStatus;
  pending?: AgentPendingAction | null;
  busy?: boolean;
  error?: string;
  result?: string;
}

/**
 * 生成页面上下文。空的 pipeline_id / alert_uid 不出现在 JSON 中，
 * 避免把空字符串当作有效目标发给后端。
 */
export function contextForView(view: string, pipelineId: string, alertUid?: string): AgentContext {
  const ctx: AgentContext = {
    view: typeof view === 'string' ? view.trim() : '',
  };
  const pid = typeof pipelineId === 'string' ? pipelineId.trim() : '';
  if (pid) ctx.pipeline_id = pid;
  const uid = typeof alertUid === 'string' ? alertUid.trim() : '';
  if (uid) ctx.alert_uid = uid;
  return ctx;
}

export interface AgentTarget {
  pipelineId: string;
  alertUid: string;
}

function cleanTarget(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

function hashQuery(hash: string): URLSearchParams {
  const raw = (typeof hash === 'string' ? hash : '').replace(/^#\/?/, '');
  return new URLSearchParams(raw.split('?')[1] || '');
}

/**
 * 解析助手上下文目标。预览/告警的选中项由子视图回传（live），
 * 同时以当前 hash 作为深链接/首帧兜底，避免父组件拿不到
 * history.replaceState 之后的 ?id= / ?pipeline= / ?uid=。
 */
export function agentTargetFromContext(
  view: string,
  hash: string,
  livePipelineId = '',
  liveAlertUid = '',
  fallbackPipelineId = '',
): AgentTarget {
  const params = hashQuery(hash);
  const livePipeline = cleanTarget(livePipelineId);
  const liveAlert = cleanTarget(liveAlertUid);
  const fallback = cleanTarget(fallbackPipelineId);
  const hashPipeline = cleanTarget(params.get('pipeline'));
  const hashAlert = cleanTarget(params.get('uid') || params.get('alert'));

  if (view === 'impl' || view === 'wall') {
    return { pipelineId: livePipeline || fallback, alertUid: liveAlert };
  }
  if (view === 'preview') {
    return {
      pipelineId:
        livePipeline || fallback || cleanTarget(params.get('id')),
      alertUid: '',
    };
  }
  if (view === 'alerts') {
    return {
      pipelineId: livePipeline || fallback || hashPipeline,
      alertUid: liveAlert || hashAlert,
    };
  }
  return { pipelineId: livePipeline || fallback, alertUid: '' };
}

/**
 * 确认卡状态机：只有 pending 能迁移到终态；已确认/已取消/已过期/失败
 * 不可回退，重复事件保持原状态（幂等）。
 */
export function confirmTransition(
  state: AgentUiState,
  event: 'confirm' | 'cancel' | 'expire' | 'fail',
): AgentUiState {
  if (!state || state.status !== 'pending') return state;
  if (event === 'confirm') return { ...state, status: 'confirmed', busy: false };
  if (event === 'cancel') return { ...state, status: 'cancelled', busy: false };
  if (event === 'expire') return { ...state, status: 'expired', busy: false };
  if (event === 'fail') return { ...state, status: 'failed', busy: false };
  return state;
}

/**
 * 健康门禁：必须同时 ok/enabled/tool_calling 才能显示悬浮球。
 * tool_calling 为 null（未配置/未探测）同样视为不可用——失败关闭。
 */
export function healthUsable(health: AgentHealth | null | undefined): boolean {
  if (!health) return false;
  return (
    health.ok === true &&
    health.enabled === true &&
    health.tool_calling === true
  );
}

/**
 * 确认卡剩余秒数：过期时间为 epoch 毫秒，向上取整；非法/已过期返回 0。
 * 由面板的定时器每秒调用，避免把过期时间当成永不失效。
 */
export function remainingSeconds(expiresAt: number, now: number): number {
  if (!Number.isFinite(expiresAt) || !Number.isFinite(now)) return 0;
  return Math.max(0, Math.ceil((expiresAt - now) / 1000));
}

/**
 * 确认接口可能 HTTP 200 + ok:false + failed 卡，因此必须同时看 ok 与
 * 卡片 data.status；expired 单独映射，其余失败一律 fail（失败关闭）。
 */
export function confirmEventForResult(
  ok: boolean,
  cardStatus: string,
): 'confirm' | 'expire' | 'fail' {
  if (cardStatus === 'expired') return 'expire';
  if (
    ok === true &&
    cardStatus !== 'failed' &&
    cardStatus !== 'error'
  ) {
    return 'confirm';
  }
  return 'fail';
}

/** 取消请求同样看 ok/card.status；只有确认取消成功才进入 cancelled。 */
export function cancelEventForResult(
  ok: boolean,
  cardStatus: string,
): 'cancel' | 'expire' | 'fail' {
  if (cardStatus === 'expired') return 'expire';
  if (
    ok === true &&
    cardStatus !== 'failed' &&
    cardStatus !== 'error'
  ) {
    return 'cancel';
  }
  return 'fail';
}

/** 异步确认/取消返回时，只允许更新仍指向同一个 action_id 的确认卡。 */
export function confirmActionMatches(
  state: AgentUiState | null,
  actionId: string,
): boolean {
  if (!state || !actionId) return false;
  return state.pending?.action_id === actionId;
}

const HTTP_HREF = /^https?:\/\/[^\s]+$/i;

/**
 * 卡片深链白名单：仅 http(s) 和站内 hash（#/impl 等）。
 * 拒绝 javascript:/data:/vbscript:/file:、协议相对 //host、普通相对路径。
 */
export function safeHref(href: string): string | null {
  if (typeof href !== 'string') return null;
  const value = href.trim();
  if (!value) return null;
  if (value.startsWith('#')) return value;
  if (!HTTP_HREF.test(value)) return null;
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    return value;
  } catch {
    return null;
  }
}

const ERROR_TEXT: Record<string, string> = {
  unauthorized: '登录已失效，请重新登录',
  forbidden: '没有权限执行该操作',
  agent_disabled: 'AI 助手未启用，请联系管理员',
  agent_not_configured: 'AI 助手未配置或未启动',
  agent_unavailable: 'AI 助手服务暂不可用，请稍后重试',
  invalid_session: '会话已过期，请开始新对话',
  invalid_request: '请求内容不合法，请修改后重试',
  rate_limited: '请求过于频繁，请稍后重试',
  concurrency_limited: '助手正忙，请稍后重试',
  request_timeout: '助手响应超时，请稍后重试',
  model_error: '模型服务暂时不可用，请稍后重试',
  tool_calling_unsupported: '当前模型不支持工具调用，无法使用 AI 助手',
  audit_failed: '审计记录失败，操作未执行，请检查审计目录后重试',
  action_expired: '操作已过期，请重新发起',
  action_cancelled: '操作已取消，请重新发起',
  action_forbidden: '没有权限执行该操作',
  action_not_found: '操作不存在或已失效，请重新发起',
  action_unavailable: '操作服务暂不可用，请稍后重试',
  payload_too_large: '请求内容过大，请精简后重试',
  not_found: '请求的资源不存在',
  conflict: '操作状态已变化，请刷新后重试',
  unavailable: '服务暂时不可用，请稍后重试',
  http_error: '助手请求失败，请稍后重试',
  network_error: '无法连接助手服务，请检查网络或稍后重试',
  bad_response: '助手返回的内容无法识别，请稍后重试',
  aborted: '请求已取消',
};

/** 将后端稳定错误码映射为可操作提示；未知码不原样回显。 */
export function errorText(code: string): string {
  if (typeof code !== 'string') return '助手服务异常，请稍后重试';
  return ERROR_TEXT[code] || '助手服务异常，请稍后重试';
}

/** 原生 AbortError 是用户主动取消，不是失败。 */
export function isAbortError(err: unknown): boolean {
  return (
    typeof err === 'object' &&
    err !== null &&
    (err as { name?: unknown }).name === 'AbortError'
  );
}

/**
 * 把异常转换为界面提示：AbortError 返回 null（静默取消），其余只按
 * 稳定错误码映射，绝不直接回显后端/代理的原始 message。
 */
export function uiErrorText(err: unknown): string | null {
  if (isAbortError(err)) return null;
  const code =
    typeof err === 'object' &&
    err !== null &&
    typeof (err as { code?: unknown }).code === 'string'
      ? ((err as { code: string }).code)
      : '';
  return errorText(code);
}
