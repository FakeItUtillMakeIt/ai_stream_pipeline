import type { AgentContext, AgentPendingAction } from '../api/agent';

// ===== 纯 UI 状态辅助（无 React / 无 DOM 依赖，便于 node 单测）=====

export type AgentConfirmStatus = 'pending' | 'confirmed' | 'cancelled' | 'expired';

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

/**
 * 确认卡状态机：只有 pending 能迁移到终态；已确认/已取消/已过期
 * 不可回退，重复事件保持原状态（幂等）。
 */
export function confirmTransition(
  state: AgentUiState,
  event: 'confirm' | 'cancel' | 'expire',
): AgentUiState {
  if (!state || state.status !== 'pending') return state;
  if (event === 'confirm') return { ...state, status: 'confirmed', busy: false };
  if (event === 'cancel') return { ...state, status: 'cancelled', busy: false };
  if (event === 'expire') return { ...state, status: 'expired', busy: false };
  return state;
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
