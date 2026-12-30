import { startPolling } from '../api/request';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiSettings, api, PipelineInfo } from '../api/client';
import { StateBlock, fmtTime, EVIDENCE_LABELS } from './DetailShared';
import type { ReactNode } from 'react';
import type { LivePlayerStatus, LivePlayerMeta } from './Media';
import { LivePlayer } from './Media';
import { alertsLink } from '../api/navigation';
import { publicAddress } from '../api/deviceHealth';
import type { PipelineRuntime } from '../hooks/useRuntimeStats';

export default function PipelineOverview({ settings, cur, runtime, onToggle, pending, children }: {
  settings: ApiSettings; cur: PipelineInfo; runtime?: PipelineRuntime;
  onToggle: () => void; pending: boolean; children: ReactNode;
}) {
  const [pipeErr, setPipeErr] = useState('');
  const sel = cur.id;
  const [status, setStatus] = useState<any>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusErr, setStatusErr] = useState('');
  const [statusUpdated, setStatusUpdated] = useState<number | null>(null);
  const statusSeq = useRef(0);

  const [previewNonce, setPreviewNonce] = useState(0);
  const videoElRef = useRef<HTMLVideoElement>(null);
  const [previewState, setPreviewState] = useState<LivePlayerStatus>('idle');
  const [previewMeta, setPreviewMeta] = useState<LivePlayerMeta | null>(null);
  const [previewAlerts, setPreviewAlerts] = useState<{ uid: string; ts: number; type?: string; level?: string }[]>([]);
  const [streamLowLatency, setStreamLowLatency] = useState(true);
  const [copyHint, setCopyHint] = useState('');

  const loadStatus = useCallback(async () => {
    const seq = ++statusSeq.current;
    if (!sel) {
      setStatus(null);
      setStatusErr('');
      setStatusLoading(false);
      setStatusUpdated(Date.now());
      return;
    }
    setStatusLoading(true);
    setStatusErr('');
    try {
      const r = await api.status(settings, sel);
      if (seq !== statusSeq.current) return;
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      setStatus(r.json);
      setStatusUpdated(Date.now());
    } catch (e: any) {
      if (seq === statusSeq.current) setStatusErr('状态加载失败：' + (e?.message || e));
    } finally {
      if (seq === statusSeq.current) setStatusLoading(false);
    }
  }, [sel, settings]);

  useEffect(() => {
    return startPolling(loadStatus, 5000);
  }, [loadStatus]);

  const isRunning = !!cur?.running;
  // 相对 play_url（/live/xxx/index.m3u8）按当前 origin 解析；
  // http_server 会把 /live/* 反向代理到 mediamtx 的 8888。
  const resolvePlayUrl = (u: string) => {
    if (u.startsWith('http')) return u;
    const path = u.startsWith('/') ? u : '/' + u;
    return new URL(path, window.location.origin).href;
  };
  const streamUrl = cur?.play_url ? resolvePlayUrl(cur.play_url) : '';

  useEffect(() => {
    if (!isRunning) {
      setPreviewState('idle');
      setPreviewMeta(null);
    }
  }, [isRunning]);

  useEffect(() => {
    if (!sel) {
      setPreviewAlerts([]);
      return;
    }
    let alive = true;
    const load = async () => {
      const r = await api.alerts(settings, { pipeline: sel, limit: 5, offset: 0 }).catch(() => null);
      if (alive && r?.ok) setPreviewAlerts(Array.isArray(r.json?.items) ? r.json.items : []);
    };
    const stop = startPolling(load, 10000);
    return () => {
      alive = false;
      stop();
    };
  }, [sel, settings]);

  const copyStream = async () => {
    if (!streamUrl) return;
    try {
      await navigator.clipboard.writeText(streamUrl);
      setCopyHint('已复制');
    } catch {
      setCopyHint('复制失败');
    }
    window.setTimeout(() => setCopyHint(''), 2000);
  };

  const takeSnapshot = () => {
    const video = videoElRef.current;
    setPipeErr('');
    if (!video || !video.videoWidth) {
      setPipeErr('截图失败：视频尚未就绪');
      return;
    }
    try {
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('canvas unavailable');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const link = document.createElement('a');
      link.href = canvas.toDataURL('image/png');
      link.download = `${sel || 'preview'}-${Date.now()}.png`;
      link.click();
    } catch (e: any) {
      setPipeErr('截图失败：' + (e?.message || e));
    }
  };

  const extraStatus = Object.entries(status || {}).filter(
    ([key]) => !['id', 'running', 'state', 'status', 'play_url', 'evidence_dirs'].includes(key),
  );


  const rate = (n?: number) => cur.running && n != null ? n.toFixed(1) + ' FPS' : '—';
  return (
    <div className="pv-body">
      <div className="pv-pane">
        {pipeErr && <p role="alert">{pipeErr}</p>}
        <div className="overview-strip">
          <div><span>视频帧率</span><strong>{rate(runtime?.mediaFps ?? runtime?.sourceFps)}</strong></div>
          <div><span>AI 推理</span><strong>{rate(runtime?.aiFps)}</strong></div>
          <div><span>累计丢包率</span><strong>{cur.running && runtime?.loss != null ? runtime.loss.toFixed(2) + '%' : '—'}</strong></div>
          <div><span>流重连次数</span><strong>{runtime?.retries ?? '—'}</strong></div>
        </div>
        {cur.running && cur.play_url && (
          <>
          <div className="pv-preview-head">
            <div className="pv-preview-title">
              <span className={'pv-state-badge ' + (cur.running ? 'running' : 'stopped')}>运行中</span>
              <strong>{cur.id}</strong>
              <span className={'pv-live-status ' + previewState}>
                {previewState === 'playing' ? '直播中' : previewState === 'error' ? '流异常' : previewState === 'paused' ? '已暂停' : previewState === 'ended' ? '播放结束' : previewState === 'connecting' ? '连接中' : ''}
              </span>
              <span className="pv-meta">
                {previewMeta?.width ? `${previewMeta.width}×${previewMeta.height}` : '—'}
                {previewMeta?.bitrateKbps ? ` · ${previewMeta.bitrateKbps} kbps` : ''}
              </span>
            </div>
            <div className="pv-preview-actions">
              {copyHint && <span className="pv-copy-hint">{copyHint}</span>}
              <button
                className={'btn tiny' + (streamLowLatency ? ' active' : '')}
                onClick={() => setStreamLowLatency((value) => !value)}
                title="低延迟模式对网络抖动更敏感；卡顿时切换稳定模式"
              >
                {streamLowLatency ? '低延迟' : '稳定'}
              </button>
              <button className="btn tiny" onClick={takeSnapshot}>截图</button>
              <button className="btn tiny" onClick={() => setPreviewNonce((n) => n + 1)}>重连</button>
              <button className="btn tiny" onClick={copyStream}>复制地址</button>
              <a className="btn tiny" href={streamUrl} target="_blank" rel="noreferrer">打开流</a>
              <button className="btn tiny danger" onClick={() => onToggle()} disabled={pending}>{pending ? '停止中…' : '停止'}</button>
            </div>
          </div>
          <div className="pv-live-wrap">
            <LivePlayer
              key={`${cur.id}:${cur.play_url}:${cur.running}:${previewNonce}`}
              url={cur.play_url}
              lowLatency={streamLowLatency}
              onStatus={setPreviewState}
              onMeta={setPreviewMeta}
              videoRef={videoElRef}
            />
            {previewState === 'connecting' && (
              <div className="pv-live-overlay"><span className="pv-spinner" />正在连接视频流…</div>
            )}
            {previewState === 'playing' && <span className="pv-live-badge">● LIVE</span>}
          </div>
          <div className="pv-preview-foot">
            <span>播放地址</span>
            <code>{publicAddress(cur.play_url)}</code>
            {previewState === 'error' && <span className="pv-foot-err">流异常，可尝试“重连”或检查播放地址。</span>}
          </div>
          </>
        )}
        {!cur.running && <div className="overview-note">管道未运行
          <button className="btn sm primary" disabled={pending} onClick={onToggle}>启动管道</button>
        </div>}
        {cur.running && !cur.play_url && <div className="overview-note">未配置视频预览 · 可在下方检查实时状态和告警</div>}
        {cur.running && runtime?.stream && <div className="overview-note">
          <strong className={runtime.stream.ok ? 'ok' : 'warn'}>{runtime.stream.label}</strong>
          <span className="stream-detail">{runtime.stream.detail}</span>
        </div>}
        {previewAlerts.length > 0 && (
          <div className="pv-events">
            <span className="pv-events-title">最近告警</span>
            {previewAlerts.map((alert) => (
              <button
                className="pv-event"
                key={alert.uid}
                onClick={() => {
                  location.hash = alertsLink(sel, 'records', alert.uid);
                }}
                title={alert.uid}
              >
                <span className={'pv-event-dot ' + (alert.level || '')} />
                {EVIDENCE_LABELS[alert.type || ''] || alert.type || '告警'}
                <em>{alert.ts ? new Date(alert.ts).toLocaleTimeString('zh-CN', { hour12: false }) : '—'}</em>
              </button>
            ))}
          </div>
        )}

        {children}
        <div className="pv-panel-head">
          <div>
            <h3>运行状态</h3>
            <span className="pv-sub">每 5 秒自动刷新 · 最后更新 {fmtTime(statusUpdated)}</span>
          </div>
          <button className="btn tiny" onClick={loadStatus} disabled={statusLoading}>
            {statusLoading ? '刷新中…' : '刷新'}
          </button>
        </div>

        {statusErr && status && <div className="pv-panel-err">{statusErr}</div>}

        {statusErr && !status ? (
          <StateBlock
            title="状态加载失败"
            desc={statusErr}
            icon="!"
            action={<button className="btn sm" onClick={loadStatus}>重试</button>}
          />
        ) : !status && (statusLoading || statusUpdated === null) ? (
          <StatusSkeleton />
        ) : (
          <>
            <div className="pv-status-grid">
              <StatusCard label="运行状态">
                <div className="pv-status-value">
                  <span className={'pv-status-dot ' + (cur?.running ? 'running' : 'stopped')} />
                  {cur?.running ? '运行中' : '已停止'}
                </div>
                <div className="pv-status-sub">{cur?.state || '—'}</div>
              </StatusCard>
              <StatusCard label="管道">
                <div className="pv-status-value mono">{sel || '—'}</div>
                <div className="pv-status-sub">当前选择</div>
              </StatusCard>
              <StatusCard label="播放地址">
                <code className="pv-status-code">{publicAddress(cur?.play_url || '') || '—'}</code>
                <div className="pv-status-sub">sink.play_url</div>
              </StatusCard>
              <StatusCard label="证据目录">
                {cur?.evidence_dirs?.length
                  ? <ul className="pv-dirs">{cur.evidence_dirs.map((dir) => <li key={dir}>{dir}</li>)}</ul>
                  : <div className="pv-status-value muted">—</div>}
              </StatusCard>
              {extraStatus.length > 0 && (
                <StatusCard label="其他状态" wide>
                  <div className="pv-kv-list">
                    {extraStatus.map(([key, value]) => (
                      <div className="pv-kv" key={key}>
                        <span>{key}</span>
                        <code>{publicAddress(typeof value === 'string' ? value : JSON.stringify(value))}</code>
                      </div>
                    ))}
                  </div>
                </StatusCard>
              )}
            </div>

            <details className="pv-raw">
              <summary>原始状态 JSON</summary>
              <pre className="pv-json">{JSON.stringify({ pipeline: sel, ...(status || {}) }, (_, v) => typeof v === 'string' ? publicAddress(v) : v, 2)}</pre>
            </details>
          </>
        )}

      </div>
    </div>
  );
}

function StatusCard({ label, children, wide = false }: {
  label: string; children: ReactNode; wide?: boolean;
}) {
  return (
    <div className={'pv-status-card' + (wide ? ' wide' : '')}>
      <div className="pv-status-label">{label}</div>
      {children}
    </div>
  );
}

function StatusSkeleton() {
  return (
    <div className="pv-status-grid">
      {Array.from({ length: 4 }).map((_, index) => <div className="pv-status-card ev-skeleton" key={index}><div className="ev-sk-line" /><div className="ev-sk-line short" /></div>)}
    </div>
  );
}
