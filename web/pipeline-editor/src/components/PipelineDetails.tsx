import { ReactNode, useEffect, useRef, useState } from 'react';
import { ApiSettings, PipelineInfo } from '../api/client';
import { alertsLink, detailsLink, parseRoute } from '../api/navigation';
import type { PipelineRuntime } from '../hooks/useRuntimeStats';
import PipelineOverview from './PipelineOverview';
import PipelineMetrics from './PipelineMetrics';
import AlertsView from './AlertsView';
import LogViewer from './LogViewer';

const sections = [['overview', '运行概览'], ['metrics', '性能指标'], ['logs', '运行日志'], ['alerts', '关联告警']] as const;

export default function PipelineDetails({ settings, route, pipelines, runtime, pending, error, scoped,
  onToggle, onDiagnose, onSelectionChange, children }: {
  settings: ApiSettings; route: ReturnType<typeof parseRoute>; pipelines: PipelineInfo[];
  runtime?: PipelineRuntime; pending: boolean; error: string; scoped: boolean;
  onToggle: () => void; onDiagnose: (() => void) | null;
  onSelectionChange: (id: string, uid?: string) => void; children: ReactNode;
}) {
  const [wide, setWide] = useState(false);
  const drawer = useRef<HTMLElement>(null);
  const { id, detail, fromEditor } = route;
  const cur = pipelines.find(p => p.id === id);
  const exit = fromEditor && !scoped ? '#/editor' : '#/impl';
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const background = drawer.current?.parentElement?.querySelector<HTMLElement>('.impl');
    if (background) background.inert = true;
    drawer.current?.focus();
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('.agent-drawer, .al-lightbox, .pv-drawer, dialog[open]'))
        location.hash = exit;
    };
    window.addEventListener('keydown', escape);
    return () => {
      window.removeEventListener('keydown', escape);
      if (background) background.inert = false;
      previous?.focus({ preventScroll: true });
    };
  }, [exit]);
  return <>
    <a tabIndex={-1} className="detail-mask" href={exit} aria-label="返回上页" />
    <aside className={'device-detail' + (wide ? ' expanded' : '')} ref={drawer}
      tabIndex={-1} role="dialog" aria-label="管道详情">
      <header>
        <strong>管道详情</strong>
        <select aria-label="切换管道" value={id}
          onChange={e => { location.hash = detailsLink(e.target.value, detail, fromEditor); }}>
          {!cur && <option value={id}>{id}</option>}
          {pipelines.map(p => <option key={p.id}>{p.id}</option>)}
        </select>
        <div className="spacer" />
        {onDiagnose && cur && <button className="btn sm" onClick={onDiagnose}>AI 诊断</button>}
        <button className="btn sm" onClick={() => setWide(!wide)}>{wide ? '还原' : '放大'}</button>
        <a className="btn sm" aria-label="关闭详情" href={exit}>关闭</a>
      </header>
      <nav aria-label="详情分区">
        {sections.map(([key, title]) => <a key={key} href={detailsLink(id, key, fromEditor)}
          aria-current={detail === key ? 'page' : undefined}>{title}</a>)}
        <a href={alertsLink(id, 'evidence')}>证据库 ↗</a>
      </nav>
      {error && <p role="alert">{error}</p>}
      {!cur ? <p className="impl-empty">当前列表中未找到此管道，请检查设备 ID 或等待同步。</p> :
        <div className="detail-body" key={id}>
          {detail === 'overview' && <PipelineOverview {...{ settings, cur, runtime, onToggle, pending }}>
            {children}
          </PipelineOverview>}
          {detail === 'metrics' && <PipelineMetrics settings={settings} cur={cur} />}
          {detail === 'logs' && <LogViewer settings={settings} pipeline={id} scoped={scoped} />}
          {detail === 'alerts' && <AlertsView settings={settings} initialPipeline={id} embedded
            onSelectionChange={onSelectionChange} />}
        </div>}
    </aside>
  </>;
}
