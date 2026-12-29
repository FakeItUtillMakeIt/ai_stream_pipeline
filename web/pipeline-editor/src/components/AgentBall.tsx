import { useEffect, useState } from 'react';
import type { ApiSettings } from '../api/client';
import { agentApi, type AgentHealth } from '../api/agent';
import { healthUsable } from './agentState';
import AgentPanel from './AgentPanel';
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

/**
 * 悬浮球：健康检查 + 角色门禁都通过后才出现。
 * 失败关闭——健康接口不可达、enabled=false、tool_calling!=true 均隐藏。
 */
export default function AgentBall({
  settings,
  role,
  view,
  activeId,
  alertUid, onLauncher,
}: Props) {
  const [health, setHealth] = useState<AgentHealth | null>(null);
  const [checked, setChecked] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    let inFlight = false;
    setChecked(false);

    const check = async () => {
      if (!alive || inFlight || document.hidden) return;
      inFlight = true;
      try {
        const result = await agentApi.health(settings);
        if (!alive) return;
        setHealth(result);
        setChecked(true);
        if (!healthUsable(result)) setOpen(false);
      } catch {
        if (!alive) return;
        setHealth(null);
        setChecked(true);
        setOpen(false);
      } finally {
        inFlight = false;
      }
    };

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
      alive = false;
      window.clearInterval(timer);
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [settings.baseUrl, settings.token]);

  const usable = healthUsable(health);
  useEffect(() => {
    if (!onLauncher) return;
    onLauncher(checked && usable && role !== 'anon' ? () => setOpen(true) : null);
    return () => onLauncher(null);
  }, [onLauncher, checked, usable, role]);

  if (role === 'anon' || !checked) return null;

  return (
    <>
      {usable && !open && (
        <button
          type="button"
          className="agent-ball"
          onClick={() => setOpen(true)}
          aria-label="打开 Sevnce AI Pipe 助手"
          title="Sevnce AI Pipe 助手"
        >
          <span className="agent-ball-icon" aria-hidden="true">
            ✦
          </span>
          <span className="agent-ball-label">助手</span>
        </button>
      )}
      <AgentPanel
        settings={settings}
        role={role}
        view={view}
        activeId={activeId}
        alertUid={alertUid}
        health={health}
        open={open && usable}
        onClose={() => setOpen(false)}
      />
    </>
  );
}
