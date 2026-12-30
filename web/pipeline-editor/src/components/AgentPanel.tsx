import { useEffect, useRef, useState } from 'react';
import type { ApiSettings } from '../api/client';
import {
  agentApi,
  type AgentCard,
  type AgentHealth,
  type AgentPendingAction,
} from '../api/agent';
import {
  cancelEventForResult,
  confirmActionMatches,
  confirmEventForResult,
  confirmTransition,
  contextForView,
  isAbortError,
  uiErrorText,
  type AgentUiState,
} from './agentState';
import AgentCards, { AgentConfirmCard } from './AgentCards';
import { MAX_CHATS, appendMessage, chatFingerprint, persistHistory, readHistory, type AgentMessage, type Chat } from './agentHistory';
import './agent.css';

type AgentRole = 'dev' | 'impl' | 'anon' | 'unknown';

interface TransientChat {
  input: string;
  pending: AgentPendingAction | null;
  confirmState: AgentUiState | null;
  error: string;
}

interface Props {
  settings: ApiSettings;
  role: AgentRole;
  view: string;
  activeId: string;
  alertUid?: string;
  health: AgentHealth | null;
  diagnostics: React.ReactNode;
  open: boolean;
  onClose: () => void;
}

const EMPTY_MESSAGES: AgentMessage[] = [];

const QUICK_PROMPTS: Record<'dev' | 'impl', string[]> = {
  dev: [
    '现在的在线态势',
    '列出所有管线',
    '查看系统健康',
    '最近告警',
    '算法与模型目录',
    '模板库',
  ],
  impl: [
    '现在的在线态势',
    '查看所有管线',
    '最近告警',
    '告警统计',
    '查看系统健康',
  ],
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function cardStatus(card: AgentCard): string {
  if (!isRecord(card.data)) return '';
  return typeof card.data.status === 'string' ? card.data.status : '';
}

function errorCode(err: unknown): string {
  if (!isRecord(err)) return '';
  return typeof err.code === 'string' ? err.code : '';
}

function contextLabel(view: string, activeId: string, alertUid?: string): string {
  const labels: Record<string, string> = {
    editor: '研发编辑器',
    impl: '实施台',
    wall: '大屏',
    preview: '管道详情',
    alerts: '告警中心',
  };
  const base = labels[view] || view || '页面';
  const target = (alertUid || activeId || '').trim();
  return target ? `${base} · ${target}` : base;
}

export default function AgentPanel({
  settings,
  role,
  view,
  activeId,
  alertUid,
  health,
  diagnostics,
  open,
  onClose,
}: Props) {
  const fingerprint = chatFingerprint(settings);
  const [history, setHistory] = useState(() => readHistory(fingerprint, role));
  const [showHistory, setShowHistory] = useState(false);
  const transient = useRef(new Map<number, TransientChat>());
  const active = history.chats.find(chat => chat.id === history.active);
  const messages = active?.messages ?? EMPTY_MESSAGES;
  const sessionId = active?.sessionId ?? '';
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [pending, setPending] = useState<AgentPendingAction | null>(null);
  const [confirmState, setConfirmState] = useState<AgentUiState | null>(null);
  // 独立于 confirmState：新 pending 覆盖状态时，旧请求在途仍应锁住输入。
  const [actionBusy, setActionBusy] = useState(false);
  const [now, setNow] = useState<number>(() => Date.now());

  const panelRef = useRef<HTMLElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const pushMessage = (message: Omit<AgentMessage, 'id'>, responseId?: string) => {
    const time = Date.now();
    setHistory(prev => appendMessage(prev, message, time, responseId));
  };

  useEffect(() => {
    persistHistory(fingerprint, role, history);
    for (const id of transient.current.keys()) {
      if (id && !history.chats.some(chat => chat.id === id)) transient.current.delete(id);
    }
  }, [fingerprint, role, history]);

  // 每次打开都把焦点放回输入框；关闭时面板仍挂载，但不再显示。
  const offline = Boolean(diagnostics);
  useEffect(() => {
    if (!open) return;
    if (offline) panelRef.current?.querySelector<HTMLElement>('.agent-diagnostics h3')?.focus();
    else if (showHistory) panelRef.current?.querySelector<HTMLElement>('.agent-history h3')?.focus();
    else composerRef.current?.focus();
  }, [open, offline, showHistory, history.active]);

  // 仅真正卸载时取消在途请求；关闭抽屉不打断已发起的对话。
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const panel = panelRef.current;
    if (!panel) return;
    const focusables = () =>
      Array.from(
        panel.querySelectorAll<HTMLElement>(
          'button:not([disabled]), a[href], textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        if (showHistory && !offline) setShowHistory(false);
        else onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const nodes = focusables();
      if (nodes.length === 0) return;
      const active = document.activeElement as HTMLElement | null;
      const index = active ? nodes.indexOf(active) : -1;
      if (event.shiftKey && index <= 0) {
        event.preventDefault();
        nodes[nodes.length - 1].focus();
      } else if (!event.shiftKey && (index === -1 || index === nodes.length - 1)) {
        event.preventDefault();
        nodes[0].focus();
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [open, showHistory, offline]);

  // 确认卡从 expires_at 起每秒倒计时；到点后本地进入 expired 终态。
  useEffect(() => {
    if (!pending || confirmState?.status !== 'pending' || actionBusy || confirmState.busy) return;
    const tick = () => {
      const current = Date.now();
      setNow(current);
      if (current >= pending.expires_at) {
        setConfirmState((state) =>
          state && !state.busy && state.status === 'pending'
            ? confirmTransition(state, 'expire')
            : state,
        );
      }
    };
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [pending, confirmState?.status, confirmState?.busy, actionBusy]);

  useEffect(() => {
    const body = bodyRef.current;
    if (body) body.scrollTop = body.scrollHeight;
  }, [open, offline, showHistory, messages, pending, confirmState?.status, error, busy]);

  const roleLabel = role === 'dev' ? '研发' : role === 'impl' ? '实施' : '助手';
  const defaults = QUICK_PROMPTS[role === 'dev' ? 'dev' : 'impl'];
  const prompts = activeId && (view === 'impl' || view === 'wall')
    ? ['诊断当前管道', '分析当前管道的推理帧率', ...defaults.slice(0, 4)] : defaults;
  const chip = contextLabel(view, activeId, alertUid);
  const confirmBusy = actionBusy || confirmState?.busy === true;

  const send = async (raw: string) => {
    const message = raw.trim();
    if (!message || busy || confirmBusy || active?.expired) return;
    setError('');
    setInput('');
    pushMessage({ role: 'user', text: message });
    setBusy(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await agentApi.chat(
        settings,
        {
          ...(sessionId ? { session_id: sessionId } : {}),
          message,
          context: contextForView(view, activeId, alertUid),
        },
        controller.signal,
      );
      pushMessage({
        role: 'assistant',
        text: response.reply,
        cards: response.cards,
        trace: response.trace,
      }, response.session_id);
      if (response.pending_action) {
        setNow(Date.now());
        setPending(response.pending_action);
        setConfirmState({
          status: 'pending',
          pending: response.pending_action,
          busy: false,
        });
      }
    } catch (err) {
      // 用户点击“停止”或切换新对话产生的 AbortError 不是错误。
      if (isAbortError(err)) return;
      if (errorCode(err) === 'invalid_session' && active) {
        // The server rejected this turn. Keep the old transcript and never replay it.
        setHistory(prev => ({ ...prev, chats: prev.chats.map(chat =>
          chat.id === active.id ? { ...active, expired: true } : chat) }));
        setInput(draft => draft || message);
        setPending(null);
        setConfirmState(null);
        return;
      }
      const text = uiErrorText(err);
      if (text) setError(text);
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setBusy(false);
    }
  };

  const stop = () => {
    abortRef.current?.abort();
  };

  const switchChat = (id: number, carry = '') => {
    if (busy || confirmBusy) return;
    setShowHistory(false);
    if (id === history.active) return;
    // Drafts and pending confirmations stay in memory and belong to a single chat.
    transient.current.set(history.active, { input, pending, confirmState, error });
    const saved = transient.current.get(id);
    transient.current.delete(id);
    setHistory(prev => ({ ...prev, active: id }));
    setPending(saved?.pending ?? null);
    setConfirmState(saved?.confirmState ?? null);
    setError(saved?.error ?? '');
    setInput(carry || saved?.input || '');
    setNow(Date.now());
  };

  const removeChat = (chat: Chat) => {
    if (busy || confirmBusy || !window.confirm('从此浏览器删除这段对话？删除后无法恢复。')) return;
    if (chat.id === history.active) switchChat(0);
    transient.current.delete(chat.id);
    setHistory(prev => ({ ...prev, chats: prev.chats.filter(c => c.id !== chat.id) }));
    setShowHistory(true);
  };

  // 异步确认/取消回来时只更新仍指向同一 action_id 的卡片，避免旧请求
  // 把后来出现的新 pending action 标成确认/失败。
  const applyActionState = (
    actionId: string,
    update: (state: AgentUiState) => AgentUiState,
  ) => {
    setConfirmState((state) => {
      if (!state || !confirmActionMatches(state, actionId)) return state;
      return update(state);
    });
  };

  const runAction = async (approve: boolean) => {
    if (
      !pending
      || confirmState?.status !== 'pending'
      || confirmState.busy
      || actionBusy
    ) return;
    const action = pending;
    const actionId = action.action_id;
    if (!sessionId) {
      applyActionState(actionId, (state) => ({
        ...state,
        busy: false,
        error: '会话已过期，请开始新对话',
      }));
      return;
    }
    setActionBusy(true);
    applyActionState(actionId, (state) => ({
      ...state,
      busy: true,
      error: undefined,
      result: undefined,
    }));
    try {
      const result = await agentApi.confirm(
        settings,
        sessionId,
        actionId,
        approve,
      );
      const status = cardStatus(result.card);
      if (approve) {
        const event = confirmEventForResult(result.ok, status);
        const summary =
          result.message || (event === 'confirm' ? '操作已执行' : '操作未成功');
        applyActionState(actionId, (state) => ({
          ...confirmTransition(state, event),
          result: summary,
        }));
        pushMessage({
          role: 'assistant',
          text: summary,
          cards: [result.card],
        });
        return;
      }
      // 取消必须先经服务端确认；只有 cancelled/expired 才进入终态。
      const event = cancelEventForResult(result.ok, status);
      if (event === 'cancel') {
        const summary = result.message || '已取消操作';
        applyActionState(actionId, (state) => ({
          ...confirmTransition(state, 'cancel'),
          result: summary,
        }));
        pushMessage({
          role: 'assistant',
          text: summary,
          cards: [result.card],
        });
      } else if (event === 'expire') {
        const summary = result.message || '操作已过期，请重新发起';
        applyActionState(actionId, (state) => ({
          ...confirmTransition(state, 'expire'),
          result: summary,
        }));
        pushMessage({
          role: 'assistant',
          text: summary,
          cards: [result.card],
        });
      } else {
        applyActionState(actionId, (state) => ({
          ...state,
          busy: false,
          error: result.message || '取消失败，请稍后重试',
        }));
      }
    } catch (err) {
      if (isAbortError(err)) return;
      const code = errorCode(err);
      if (code === 'action_expired') {
        applyActionState(actionId, (state) =>
          confirmTransition(state, 'expire'),
        );
        return;
      }
      if (code === 'action_cancelled') {
        applyActionState(actionId, (state) =>
          confirmTransition(state, 'cancel'),
        );
        return;
      }
      const text = uiErrorText(err);
      applyActionState(actionId, (state) => ({
        ...state,
        busy: false,
        error:
          text ||
          (approve ? '操作失败，请稍后重试' : '取消失败，请稍后重试'),
      }));
    } finally {
      setActionBusy(false);
    }
  };

  const doConfirm = () => void runAction(true);
  const doCancel = () => void runAction(false);

  const canSend = !active?.expired && input.trim().length > 0 && !busy && !confirmBusy;

  // 关闭抽屉只隐藏，不能卸载组件：messages/pending/confirmState 是会话历史。
  if (!open) return null;

  return (
    <>
      <div className="agent-drawer-mask" onClick={onClose} />
      <aside
        className="agent-drawer"
        onClick={e => {
          if (e.target instanceof Element && e.target.closest('a[href^="#/"]')) onClose();
        }}
        role="dialog"
        aria-modal="true"
        aria-label="Sevnce AI Pipe 助手"
        ref={panelRef}
      >
        <header className="agent-head">
          <div className="agent-head-main">
            <div className="agent-title">Sevnce AI Pipe 助手</div>
            <span className={role === 'dev' ? 'agent-role agent-role-dev' : 'agent-role'}>
              {roleLabel}
            </span>
          </div>
          <div className="agent-head-actions">
            {!offline && <button type="button" className="btn tiny ghost"
              disabled={busy || confirmBusy} aria-expanded={showHistory}
              onClick={() => setShowHistory(value => !value)}>
              {showHistory ? '返回对话' : '历史会话'}
            </button>}
            {!offline && <button
              type="button"
              className="btn tiny ghost"
              onClick={() => switchChat(0)}
              disabled={busy || confirmBusy}
              title="保留当前记录并开始新对话"
            >
              新对话
            </button>}
            <button
              type="button"
              className="btn tiny ghost"
              onClick={onClose}
              aria-label="关闭助手"
              title="关闭（Esc）"
            >
              ✕
            </button>
          </div>
        </header>

        {diagnostics ?? (showHistory ? (
          <section className="agent-history" aria-label="历史会话">
            <h3 tabIndex={-1}>历史会话</h3>
            <p>此浏览器最多保存 {MAX_CHATS} 段对话。过期会话可回看。</p>
            {!history.chats.length && <div className="agent-empty">暂无历史会话，发送消息后会自动保存。</div>}
            {history.chats.map(chat => (
              <div key={chat.id} className="agent-history-row">
                <button type="button" className="agent-history-open" title={chat.title}
                  aria-current={chat.id === history.active} onClick={() => switchChat(chat.id)}>
                  <strong>{chat.title}</strong>
                  <span>
                    {chat.id === history.active && '当前 · '}
                    {chat.expired && '已过期 · '}
                    {chat.updated ? new Date(chat.updated).toLocaleString('zh-CN', { hour12: false }) : '上次会话'}
                    {' · '}{chat.messages.length} 条消息
                  </span>
                </button>
                <button type="button" className="btn tiny ghost" aria-label={'删除会话 ' + chat.title}
                  onClick={() => removeChat(chat)}>删除</button>
              </div>
            ))}
          </section>
        ) : <>
        <div className="agent-context">
          <span className="chip" title="当前页面上下文">
            上下文：{chip}
          </span>
          <span className="agent-context-note">只读查询 · 写操作需确认</span>
        </div>

        <div className="agent-body" key={history.active} ref={bodyRef}>
          {messages.length === 0 && (
            <div className="agent-empty">
              <p>
                我是 Sevnce AI Pipe 的{roleLabel}助手，可以查询在线态势、管线、
                告警、日志、算法与模板。
              </p>
              <p>
                开始操作（启动/停止/确认告警）前会先展示确认卡，只有点击
                “确认执行”才会真正下发。
              </p>
            </div>
          )}

          {messages.map((message) => (
            <div
              className={'agent-msg agent-msg-' + message.role}
              key={message.id}
            >
              <div className="agent-msg-role">
                {message.role === 'user' ? '我' : '助手'}
              </div>
              <div className="agent-bubble">{message.text || '（无回复内容）'}</div>
              {message.trace && message.trace.length > 0 && (
                <details className="agent-trace">
                  <summary>工具调用（{message.trace.length}）</summary>
                  {message.trace.map((item, index) => (
                    <div className="agent-trace-row" key={index}>
                      <span className="agent-trace-tool">{item.tool}</span>
                      <span
                        className={
                          'agent-trace-status ' +
                          (item.status === 'ok' ? 'ok' : item.status === 'error' ? 'err' : '')
                        }
                      >
                        {item.status}
                      </span>
                      <span className="agent-trace-ms">{item.ms} ms</span>
                      {item.error && (
                        <span className="agent-trace-error">{item.error}</span>
                      )}
                    </div>
                  ))}
                </details>
              )}
              {message.cards && message.cards.length > 0 && (
                <AgentCards
                  cards={message.cards}
                  skipActionId={pending?.action_id}
                />
              )}
            </div>
          ))}

          {error && (
            <div className="agent-error" role="alert">
              {error}
            </div>
          )}

          {pending && (
            <AgentConfirmCard
              pending={pending}
              state={confirmState ? { ...confirmState, busy: confirmBusy } : null}
              now={now}
              onConfirm={() => void doConfirm()}
              onCancel={doCancel}
            />
          )}
        </div>

        {active?.expired ? (
          <div className="agent-expired" role="status">
            此会话已过期，历史消息仍可查看。
            <button type="button" className="btn tiny" onClick={() => switchChat(0, input)}>
              {input ? '带入新对话' : '新建对话'}
            </button>
          </div>
        ) : <div className="agent-quick" aria-label="快捷提问">
          {prompts.map((prompt) => (
            <button
              key={prompt}
              type="button"
              className="agent-quick-btn"
              onClick={() => void send(prompt)}
              disabled={busy || confirmBusy}
            >
              {prompt}
            </button>
          ))}
        </div>}

        <form
          className="agent-composer"
          onSubmit={(event) => {
            event.preventDefault();
            if (canSend) void send(input);
          }}
        >
          <textarea
            ref={composerRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== 'Enter' || event.shiftKey) return;
              // 中文输入法组合阶段的 Enter 只用于选词，不能发送。
              if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return;
              event.preventDefault();
              if (canSend) void send(input);
            }}
            placeholder="描述你想查询或执行的操作…（Enter 发送，Shift+Enter 换行）"
            aria-label="给助手发送消息"
            rows={3}
            readOnly={active?.expired}
            disabled={confirmBusy}
          />
          <div className="agent-compose-actions">
            {busy && (
              <button type="button" className="btn tiny" onClick={stop}>
                停止
              </button>
            )}
            <button type="submit" className="btn primary sm" disabled={!canSend}>
              {busy ? '处理中…' : '发送'}
            </button>
          </div>
        </form>

        <div className="agent-foot">
          {health?.model ? `模型 ${health.model}` : 'AI 助手'}
          {' · '}
          {health?.backend === 'ok' ? '后端正常' : '后端不可达'}
        </div>
        </>)}
      </aside>
    </>
  );
}
