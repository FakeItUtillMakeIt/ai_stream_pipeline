import type { ReactNode } from 'react';

export const EVIDENCE_LABELS: Record<string, string> = {
  person_intrusion: '人员入侵',
  child_near_wall: '儿童靠近边界',
  child_near_boundary: '儿童靠近边界',
  fighting: '打架',
  fall_down: '跌倒',
  climb: '攀爬',
  loitering: '人员徘徊',
  helmet: '未戴安全帽',
  work_clothes: '未穿工作服',
  phone: '玩手机',
  smoking: '吸烟',
  safety_belt: '未系安全带',
  sleeping: '睡岗',
};

export function fmtTime(ts: number | null) {
  if (!ts) return '—';
  return new Date(ts).toLocaleTimeString('zh-CN', { hour12: false });
}

export function StateBlock({ title, desc, icon = '·', action }: {
  title: string; desc?: string; icon?: string; action?: ReactNode;
}) {
  return (
    <div className="pv-state">
      <div className="pv-state-icon">{icon}</div>
      <div className="pv-state-title">{title}</div>
      {desc && <div className="pv-state-desc">{desc}</div>}
      {action && <div className="pv-state-action">{action}</div>}
    </div>
  );
}
