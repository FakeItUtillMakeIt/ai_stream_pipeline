import { AgentRequestError, type AgentHealth } from '../api/agent';

// Never display raw gateway messages, URLs, or exception details in the drawer.
export function healthFailure(error: unknown): string {
  if (error instanceof AgentRequestError) {
    switch (error.status) {
      case 404: return '未找到助手接口（404）。请检查后端的 AI_STREAM_AGENT_URL 和 Web 代理配置。';
      case 502:
      case 503: return '无法连接助手服务。请确认 Agent 已启动，且后端配置的地址和端口正确。';
      case 401:
      case 403: return '无法访问助手接口，请重新登录或检查访问权限。';
    }
    if (error.code === 'request_timeout') return '健康检查超时，请稍后重试。';
    if (error.code === 'bad_response') return '健康检查响应无效，请检查 Web 代理和 Agent 版本。';
  }
  return '健康检查失败，请检查网络和后端服务。';
}

function toolHint(code?: string): string {
  switch (code) {
    case 'http_404': return '模型网关返回 404。请检查 AGENT_LLM_BASE_URL 和模型名。助手会自动追加 /chat/completions。';
    case 'http_401':
    case 'http_403': return '模型网关拒绝访问，请检查模型密钥和调用权限。';
    case 'http_402': return '模型网关要求付费，请检查账户余额或订阅。';
    case 'http_429': return '模型调用受限，请稍后重试或检查配额。';
    case 'http_400':
    case 'http_422': return '模型网关拒绝了探测请求，请检查模型名和工具调用参数支持。';
    case 'timeout': return '模型探测超时，请检查网络和网关响应时间。';
    case 'llm_unreachable': return '模型网关无法连接，请检查网关地址和网络代理。';
    case 'gateway_error': return '模型网关暂时异常，请稍后重试。';
    case 'bad_json':
    case 'bad_response': return '模型响应格式异常，请检查网关的 Chat Completions 兼容性。';
    default: return '请检查模型网关地址、密钥、模型名及工具调用支持。';
  }
}

function Check({ name, status, hint }: { name: string; status: string; hint?: string }) {
  const outcome = hint ? 'fail' : status === '未检测' ? 'unknown' : 'ok';
  return (
    <div className={'agent-check ' + outcome}>
      <dt>{name}</dt>
      <dd>{status}</dd>
      {hint && <dd className="agent-check-hint">{hint}</dd>}
    </div>
  );
}

interface Props {
  health: AgentHealth | null;
  failure: string;
  checkedAt: number;
  checking: boolean;
  retry: () => void;
}

export default function AgentDiagnostics({ health, failure, checkedAt, checking, retry }: Props) {
  const configured = health?.llm === 'configured';
  const connected = health?.backend === 'ok';
  const tools = health?.tool_calling === true;
  const serviceHint = failure || (health && !health.ok ? '助手自检异常，请检查 Agent 运行日志。'
    : health && !health.enabled ? '请设置 AGENT_ENABLED=1 并重启 Agent。' : undefined);
  return (
    <section className="agent-diagnostics" aria-label="助手连接诊断">
      <h3 tabIndex={-1} aria-live="polite">{checkedAt ? '助手暂不可用' : '正在连接助手'}</h3>
      <p>连接恢复后自动返回对话，当前草稿会保留。</p>
      <dl>
        <Check name="助手服务" status={!checkedAt ? '未检测' : !health ? '连接失败'
          : !health.ok ? '异常' : !health.enabled ? '未启用' : '正常'} hint={serviceHint} />
        <Check name="后端连接" status={!health ? '未检测' : connected ? '正常' : '不可达'}
          hint={health && !connected ? '请检查 AGENT_BACKEND_URL 和后端服务。使用代理时，确认本机地址已绕过代理。' : undefined} />
        <Check name="模型配置" status={!health ? '未检测' : configured ? '已配置' : '不完整'}
          hint={health && !configured ? '请补齐模型网关地址、密钥和模型名，再重启 Agent。' : undefined} />
        <Check name="工具调用" status={!configured ? '未检测' : tools ? '通过' : '未通过'}
          hint={configured && !tools ? toolHint(health?.tool_error) : undefined} />
      </dl>
      {health?.model && <p>当前模型 · {health.model}</p>}
      <div className="agent-recheck">
        <span aria-live="polite">{checking ? '正在检测…' : '上次检测 ' + new Date(checkedAt).toLocaleTimeString('zh-CN', { hour12: false })}</span>
        <button type="button" className="btn primary sm" disabled={checking} onClick={retry}>重新检测</button>
      </div>
      <p>页面可见时每分钟自动检测。{configured && !tools && '模型探测失败后，30 秒内会复用上次结果。'}</p>
    </section>
  );
}
