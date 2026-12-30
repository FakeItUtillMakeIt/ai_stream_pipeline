import { useEffect, useRef, useState } from 'react';
import type { ApiSettings } from '../api/client';
import { agentApi, type AgentHealth } from '../api/agent';
import { healthUsable } from './agentState';
import AgentDiagnostics, { healthFailure } from './AgentDiagnostics';
import AgentPanel from './AgentPanel';
import { chatFingerprint } from './agentHistory';
import './agent.css';

type AgentRole = 'dev' | 'impl' | 'anon' | 'unknown';

// 启动时 agent/LLM 可能尚未就绪；60s 一次 + 窗口重新聚焦时重试即可，
// 单飞 inFlight 防止并发/抖动时刷屏请求。
const HEALTH_RECHECK_MS = 60_000;

interface Props {
  settings: ApiSettings;
  role: AgentRole;
  view: string;
  activeId: string;
  alertUid?: string;
  onLauncher?: (launch: (() => void) | null) => void;
}

export default function AgentBall(props: Props) {
  if (props.role === 'anon' || props.role === 'unknown') return null;
  // A changed account must not inherit a previous drawer, draft or health result.
  return <AgentSession key={props.role + ':' + chatFingerprint(props.settings)} {...props} />;
}

function AgentSession({
  settings,
  role,
  view,
  activeId,
  alertUid, onLauncher,
}: Props) {
  const [health, setHealth] = useState<AgentHealth | null>(null);
  const [checkedAt, setCheckedAt] = useState(0);
  const [checking, setChecking] = useState(true);
  const [failure, setFailure] = useState('');
  const retry = useRef<() => void>(() => {});
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let inFlight = false;

    const check = async () => {
      if (controller.signal.aborted || inFlight || document.hidden) return;
      inFlight = true;
      setChecking(true);
      try {
        const result = await agentApi.health(settings, controller.signal);
        if (controller.signal.aborted) return;
        setHealth(result);
        setFailure('');
      } catch (error) {
        if (controller.signal.aborted) return;
        setHealth(null);
        setFailure(healthFailure(error));
      } finally {
        inFlight = false;
        if (!controller.signal.aborted) {
          setCheckedAt(Date.now());
          setChecking(false);
        }
      }
    };

    retry.current = check;
    void check();
    // agent 服务/LLM 可能晚于页面启动；有界重试，不轮询轰炸。
    const timer = window.setInterval(() => { void check(); }, HEALTH_RECHECK_MS);
    const onFocus = () => { void check(); };
    const onVisibility = () => {
      if (document.visibilityState === 'visible') void check();
    };
    window.addEventListener('focus', onFocus);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [settings.baseUrl, settings.token]);

  const usable = healthUsable(health);
  useEffect(() => {
    if (!onLauncher) return;
    onLauncher(usable ? () => setOpen(true) : null);
    return () => onLauncher(null);
  }, [onLauncher, usable]);

  const label = usable ? '打开 Sevnce AI Pipe 助手' : '查看助手连接诊断';

  return (
    <>
      {!open && (
        <button
          type="button"
          className={usable ? 'agent-ball' : 'agent-ball offline'}
          onClick={() => setOpen(true)}
          aria-label={label}
          title={label}
        >
          <span className="agent-ball-icon" aria-hidden="true">
            ✦
          </span>
          <span className="agent-ball-label">{usable ? '助手' : checkedAt ? '离线' : '检测中'}</span>
        </button>
      )}
      <AgentPanel
        settings={settings}
        role={role}
        view={view}
        activeId={activeId}
        alertUid={alertUid}
        health={health}
        open={open}
        diagnostics={usable ? null : (
          <AgentDiagnostics health={health} failure={failure} checkedAt={checkedAt}
            checking={checking} retry={() => retry.current()} />
        )}
        onClose={() => setOpen(false)}
      />
    </>
  );
}
