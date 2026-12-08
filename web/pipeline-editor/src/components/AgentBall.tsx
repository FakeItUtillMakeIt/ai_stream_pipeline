import { useEffect, useState } from 'react';
import type { ApiSettings } from '../api/client';
import { agentApi, type AgentHealth } from '../api/agent';
import { healthUsable } from './agentState';
import AgentPanel from './AgentPanel';
import './agent.css';

type AgentRole = 'dev' | 'impl' | 'anon' | 'unknown';

interface Props {
  settings: ApiSettings;
  role: AgentRole;
  view: string;
  activeId: string;
  alertUid?: string;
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
  alertUid,
}: Props) {
  const [health, setHealth] = useState<AgentHealth | null>(null);
  const [checked, setChecked] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    setChecked(false);
    agentApi
      .health(settings)
      .then((result) => {
        if (!alive) return;
        setHealth(result);
        setChecked(true);
        if (!healthUsable(result)) setOpen(false);
      })
      .catch(() => {
        if (!alive) return;
        setHealth(null);
        setChecked(true);
        setOpen(false);
      });
    return () => {
      alive = false;
    };
  }, [settings.baseUrl, settings.token]);

  if (role === 'anon' || !checked || !healthUsable(health)) return null;

  if (open) {
    return (
      <AgentPanel
        settings={settings}
        role={role}
        view={view}
        activeId={activeId}
        alertUid={alertUid}
        health={health}
        onClose={() => setOpen(false)}
      />
    );
  }

  return (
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
  );
}
