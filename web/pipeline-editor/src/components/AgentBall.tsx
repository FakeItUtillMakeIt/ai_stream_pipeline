import { useEffect, useRef, useState, type PointerEvent } from 'react';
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

  return (
    <>
      <AgentLauncher usable={usable} checked={!!checkedAt} open={open} onOpen={() => setOpen(true)} />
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

const POSITION_KEY = 'agentBallPosition';
type Position = { x: number; y: number };

function readPosition(): Position | null {
  try {
    const pos = JSON.parse(localStorage.getItem(POSITION_KEY) || 'null');
    if (pos && [pos.x, pos.y].every(n => Number.isFinite(n) && n >= 0 && n <= 100)) return pos;
  } catch { /* Private browsing or invalid saved position. */ }
  return null;
}

// Store percentages of the space the button can travel, so it stays on screen after resizing.
function positionAt(left: number, top: number, button: HTMLButtonElement): Position {
  const percent = (value: number, space: number) =>
    space > 0 ? Math.max(0, Math.min(100, value * 100 / space)) : 0;
  return {
    x: percent(left, document.documentElement.clientWidth - button.offsetWidth),
    y: percent(top, document.documentElement.clientHeight - button.offsetHeight),
  };
}

function AgentLauncher({ usable, checked, open, onOpen }: {
  usable: boolean; checked: boolean; open: boolean; onOpen: () => void;
}) {
  const [position, setPosition] = useState(readPosition);
  const drag = useRef<{
    pointer: number; x: number; y: number; offsetX: number; offsetY: number;
    origin: Position | null; moved: boolean;
  } | null>(null);
  const skipClick = useRef(false);
  const label = usable ? '打开 Sevnce AI Pipe 助手' : '查看助手连接诊断';

  const save = (pos: Position | null) => {
    setPosition(pos);
    try {
      if (pos) localStorage.setItem(POSITION_KEY, JSON.stringify(pos));
      else localStorage.removeItem(POSITION_KEY);
    } catch { /* Keep the position in memory when storage is disabled. */ }
  };

  const start = (event: PointerEvent<HTMLButtonElement>) => {
    if (!event.isPrimary || event.button !== 0 || drag.current) return;
    const rect = event.currentTarget.getBoundingClientRect();
    event.currentTarget.setPointerCapture(event.pointerId);
    skipClick.current = false;
    drag.current = {
      pointer: event.pointerId, x: event.clientX, y: event.clientY,
      offsetX: event.clientX - rect.left, offsetY: event.clientY - rect.top,
      origin: position, moved: false,
    };
  };

  const move = (event: PointerEvent<HTMLButtonElement>) => {
    const d = drag.current;
    if (!d || d.pointer !== event.pointerId) return;
    if (!d.moved && Math.hypot(event.clientX - d.x, event.clientY - d.y) < 5) return;
    d.moved = true;
    setPosition(positionAt(event.clientX - d.offsetX, event.clientY - d.offsetY, event.currentTarget));
  };

  const finish = (event: PointerEvent<HTMLButtonElement>) => {
    const d = drag.current;
    if (!d || d.pointer !== event.pointerId) return;
    drag.current = null;
    if (!d.moved) return;
    skipClick.current = true;
    if (event.type === 'pointerup') {
      save(positionAt(event.clientX - d.offsetX, event.clientY - d.offsetY, event.currentTarget));
    } else {
      setPosition(d.origin);
    }
  };

  if (open) return null;
  return (
    <button
      type="button"
      className={usable ? 'agent-ball' : 'agent-ball offline'}
      style={position ? {
        left: `${position.x}%`, top: `${position.y}%`, right: 'auto', bottom: 'auto',
        transform: `translate(-${position.x}%, -${position.y}%)`,
      } : undefined}
      onPointerDown={start}
      onPointerMove={move}
      onPointerUp={finish}
      onPointerCancel={finish}
      onLostPointerCapture={finish}
      onClick={event => {
        if (!skipClick.current || event.detail === 0) onOpen();
      }}
      onKeyDown={event => {
        if (drag.current) return;
        const offsets: Record<string, number[]> = {
          ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12],
        };
        if (event.key !== 'Home' && !offsets[event.key]) return;
        event.preventDefault();
        event.stopPropagation();
        if (event.key === 'Home') return save(null);
        const [dx, dy] = offsets[event.key];
        const rect = event.currentTarget.getBoundingClientRect();
        save(positionAt(rect.left + dx, rect.top + dy, event.currentTarget));
      }}
      aria-label={label}
      title={label + ' · 拖动或用方向键移动，Home 复位'}
    >
      <span className="agent-ball-icon" aria-hidden="true">✦</span>
      <span className="agent-ball-label">{usable ? '助手' : checked ? '离线' : '检测中'}</span>
    </button>
  );
}
