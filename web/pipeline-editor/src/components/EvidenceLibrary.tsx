import { startPolling } from '../api/request';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ApiSettings, api } from '../api/client';
import { StateBlock, fmtTime, EVIDENCE_LABELS } from './DetailShared';
import { MediaImg, StreamVideo } from './Media';
type EvidenceKind = 'all' | 'image' | 'video';

interface EvFile {
  dir_index: number;
  name: string;
  kind: string;
  size: number;
  mtime_ms?: number;
  // 服务端目录用途分类（snapshot/video/event），旧后端可能缺省
  category?: string;
}

interface EvidenceMeta {
  typeKey: string;
  typeLabel: string;
  ts: number | null;
  timeText: string;
}

interface EvItem extends EvFile, EvidenceMeta {
  key: string;
  mediaKind: 'image' | 'video';
}

function evidenceLabel(key: string): string {
  if (!key) return '证据';
  return EVIDENCE_LABELS[key] || key.replace(/_/g, ' ');
}

function parseEvidenceName(name: string): EvidenceMeta {
  const base = name.replace(/\.[^.]+$/, '');
  const m = base.match(/^(.*)_(\d{8})_(\d{6})(?:_(\d{3}))?$/);
  if (!m) return { typeKey: '', typeLabel: '证据', ts: null, timeText: '' };
  const [, typeKey, d, t, ms] = m;
  const ts = new Date(
    `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}T${t.slice(0, 2)}:${t.slice(2, 4)}:${t.slice(4, 6)}`,
  ).getTime() + (ms ? Number(ms) : 0);
  if (!Number.isFinite(ts)) return { typeKey, typeLabel: evidenceLabel(typeKey), ts: null, timeText: '' };
  return { typeKey, typeLabel: evidenceLabel(typeKey), ts, timeText: new Date(ts).toLocaleString('zh-CN', { hour12: false }) };
}

function fmtSize(n: number) {
  if (!n && n !== 0) return '-';
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1048576).toFixed(1) + ' MB';
}


export default function EvidenceLibrary({ settings, sel }: { settings: ApiSettings; sel: string }) {
  const [files, setFiles] = useState<EvFile[]>([]);
  const filesRef = useRef<EvFile[]>([]);
  filesRef.current = files;
  const [filesTotal, setFilesTotal] = useState(0);
  const [filesHasMore, setFilesHasMore] = useState(false);
  const [retentionHours, setRetentionHours] = useState(0);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesErr, setFilesErr] = useState('');
  const [filesUpdated, setFilesUpdated] = useState<number | null>(null);
  const [evQuery, setEvQuery] = useState('');
  const [evKind, setEvKind] = useState<EvidenceKind>('all');
  const [evCat, setEvCat] = useState<'all' | 'event' | 'snapshot' | 'video'>('all');
  const [evRange, setEvRange] = useState<'all' | 'today' | '7d' | '30d'>('all');
  const [evChecked, setEvChecked] = useState<Record<string, boolean>>({});
  const [evBatchBusy, setEvBatchBusy] = useState(false);
  const [evSelected, setEvSelected] = useState<EvItem | null>(null);
  const [downloading, setDownloading] = useState('');
  const evSeq = useRef(0);

  const loadEvidence = useCallback(async (append = false) => {
    const seq = ++evSeq.current;
    if (!sel) {
      setFiles([]);
      setFilesTotal(0);
      setFilesHasMore(false);
      setRetentionHours(0);
      setFilesErr('');
      setFilesLoading(false);
      setFilesUpdated(Date.now());
      return;
    }
    setFilesLoading(true);
    setFilesErr('');
    try {
      const now = Date.now();
      const today = new Date();
      today.setHours(0, 0, 0, 0);
      const from = evRange === 'today'
        ? today.getTime()
        : evRange === '7d'
          ? now - 7 * 864e5
          : evRange === '30d'
            ? now - 30 * 864e5
            : 0;
      const r = await api.evidenceList(settings, sel, {
        limit: 60,
        offset: append ? filesRef.current.length : 0,
        kind: evKind !== 'all' ? evKind : undefined,
        q: evQuery.trim() || undefined,
        from: from > 0 ? from : undefined,
      });
      if (seq !== evSeq.current) return;
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const incoming: EvFile[] = Array.isArray(r.json?.files) ? r.json.files : [];
      if (append) {
        setFiles((prev) => {
          const seen = new Set(prev.map((f) => `${f.dir_index}/${f.name}`));
          const merged = prev.slice();
          for (const file of incoming) {
            const key = `${file.dir_index}/${file.name}`;
            if (!seen.has(key)) { seen.add(key); merged.push(file); }
          }
          return merged;
        });
      } else {
        setFiles(incoming);
      }
      setFilesTotal(Number(r.json?.total) || incoming.length);
      setFilesHasMore(!!r.json?.has_more);
      setRetentionHours(Number(r.json?.retention_hours) || 0);
      setFilesUpdated(Date.now());
    } catch (e: any) {
      if (seq === evSeq.current) setFilesErr('证据加载失败：' + (e?.message || e));
    } finally {
      if (seq === evSeq.current) setFilesLoading(false);
    }
  }, [sel, settings, evKind, evQuery, evRange]);

  useEffect(() => {
    setEvChecked({});
  }, [evQuery, evKind, evRange, evCat]);

  useEffect(() => {
    let first = true;
    return startPolling(async () => {
      if (first || filesRef.current.length <= 60) await loadEvidence(false);
      first = false;
    }, 10000);
  }, [loadEvidence]);

  useEffect(() => {
    if (!evSelected) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setEvSelected(null); };
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener('keydown', onKey);
    };
  }, [evSelected]);

  const evidenceItems = useMemo<EvItem[]>(() => {
    const query = evQuery.trim().toLowerCase();
    const now = Date.now();
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const cutoff = evRange === 'today'
      ? today.getTime()
      : evRange === '7d'
        ? now - 7 * 864e5
        : evRange === '30d'
          ? now - 30 * 864e5
          : 0;
    return files.map((file) => {
      const meta = parseEvidenceName(file.name);
      const ts = file.mtime_ms && file.mtime_ms > 0 ? file.mtime_ms : meta.ts;
      const timeText = ts ? new Date(ts).toLocaleString('zh-CN', { hour12: false }) : meta.timeText;
      const mediaKind: 'image' | 'video' = file.kind === 'video' || /\.(mp4|avi|mkv|mov|webm)$/i.test(file.name)
        ? 'video'
        : 'image';
      return { ...file, ...meta, ts, timeText, mediaKind, key: `${file.dir_index}/${file.name}` };
    }).filter((item) => {
      if (evKind !== 'all' && item.mediaKind !== evKind) return false;
      if (evCat !== 'all' && (item.category || '') !== evCat) return false;
      if (cutoff > 0 && (!item.ts || item.ts < cutoff)) return false;
      if (!query) return true;
      return [item.name, item.typeLabel, item.timeText].some((text) => text.toLowerCase().includes(query));
    }).sort((a, b) => (b.ts ?? 0) - (a.ts ?? 0) || b.name.localeCompare(a.name));
  }, [files, evKind, evCat, evQuery, evRange]);

  const evCheckedItems = evidenceItems.filter((item) => evChecked[item.key]);

  const evidenceGroups = useMemo(() => {
    const map = new Map<string, { label: string; items: EvItem[] }>();
    for (const item of evidenceItems) {
      const key = item.ts ? new Date(item.ts).toISOString().slice(0, 10) : 'unknown';
      const label = item.ts
        ? new Date(item.ts).toLocaleDateString(undefined, { year: 'numeric', month: '2-digit', day: '2-digit' })
        : '未知时间';
      if (!map.has(key)) map.set(key, { label, items: [] });
      map.get(key)!.items.push(item);
    }
    return [...map.entries()]
      .map(([key, value]) => ({ key, ...value }))
      .sort((a, b) => {
        if (a.key === 'unknown') return 1;
        if (b.key === 'unknown') return -1;
        return b.key.localeCompare(a.key);
      });
  }, [evidenceItems]);

  const downloadEvidence = async (item: EvItem) => {
    setDownloading(item.key);
    try {
      const url = api.evidenceFileUrl(settings, sel, item.dir_index, item.name);
      const res = await fetch(url, {
        headers: settings.token ? { Authorization: `Bearer ${settings.token}` } : {},
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = item.name;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (e: any) {
      setFilesErr('下载失败：' + (e?.message || e));
    } finally {
      setDownloading('');
    }
  };

  const downloadSelectedEvidence = async () => {
    const selected = evCheckedItems;
    if (!selected.length) return;
    setEvBatchBusy(true);
    try {
      for (const item of selected) await downloadEvidence(item);
    } finally {
      setEvBatchBusy(false);
    }
  };


  return (
    <div className="pv-body">
      <div className="pv-pane" id="pv-panel" role="tabpanel">
        <div className="ev-toolbar">
          <input
            className="ev-search"
            value={evQuery}
            onChange={(e) => setEvQuery(e.target.value)}
            placeholder="搜索类型 / 文件名 / 时间"
            aria-label="搜索证据"
          />
          <div className="ev-filters" role="group" aria-label="证据来源分类">
            {([['all', '全部来源'], ['event', '事件片段'], ['snapshot', '快照'], ['video', '录像']] as const).map(([cat, label]) => (
              <button
                key={cat}
                className={'ev-filter' + (evCat === cat ? ' on' : '')}
                onClick={() => setEvCat(cat)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="ev-filters">
            {(['all', 'image', 'video'] as const).map((kind) => (
              <button
                key={kind}
                className={'ev-filter' + (evKind === kind ? ' on' : '')}
                onClick={() => setEvKind(kind)}
              >
                {kind === 'all' ? '全部' : kind === 'image' ? '图片' : '视频'}
              </button>
            ))}
          </div>
          <select className="ev-range" value={evRange} onChange={(e) => setEvRange(e.target.value as typeof evRange)} aria-label="证据时间范围">
            <option value="all">全部时间</option>
            <option value="today">今天</option>
            <option value="7d">近 7 天</option>
            <option value="30d">近 30 天</option>
          </select>
          <button
            className="btn tiny ghost"
            onClick={() => setEvChecked(Object.fromEntries(evidenceItems.map((item) => [item.key, true])))}
            disabled={evidenceItems.length === 0}
          >
            全选本页
          </button>
          {evCheckedItems.length > 0 && (
            <button className="btn tiny" onClick={downloadSelectedEvidence} disabled={evBatchBusy}>
              {evBatchBusy ? '下载中…' : `下载选中 ${evCheckedItems.length}`}
            </button>
          )}
          <div className="spacer" />
          <span className="ev-count">
            {files.length} / {filesTotal || files.length} 条 · 更新 {fmtTime(filesUpdated)}{retentionHours > 0 ? ` · 保留 ${retentionHours}h` : ''}
          </span>
          <button className="btn tiny" onClick={() => loadEvidence(false)} disabled={filesLoading}>
            {filesLoading ? '刷新中…' : '刷新'}
          </button>
        </div>

        {filesErr && files.length > 0 && <div className="pv-panel-err">{filesErr}</div>}

        {filesLoading && files.length === 0 ? (
          <EvidenceSkeleton />
        ) : filesErr && files.length === 0 ? (
          <StateBlock
            title="证据加载失败"
            desc={filesErr}
            icon="!"
            action={<button className="btn sm" onClick={() => loadEvidence(false)}>重试</button>}
          />
        ) : files.length === 0 && filesUpdated === null ? (
          <EvidenceSkeleton />
        ) : files.length === 0 ? (
          <StateBlock
            title="暂无证据"
            desc="有告警且管道包含 evidence 节点时，会自动生成图片/视频证据。"
            icon="□"
            action={<button className="btn sm" onClick={() => loadEvidence(false)}>重新扫描</button>}
          />
        ) : evidenceItems.length === 0 ? (
          <StateBlock title="没有匹配的证据" desc="试试清空搜索或切换图片/视频筛选。" icon="⌕" />
        ) : (
          <>
            <div className="ev-days">
            {evidenceGroups.map((group) => (
              <section className="ev-day" key={group.key}>
                <div className="ev-day-title">
                  <span>{group.label}</span>
                  <span className="ev-day-count">{group.items.length} 条</span>
                </div>
                <div className="ev-grid">
                  {group.items.map((item) => {
                    const url = api.evidenceFileUrl(settings, sel, item.dir_index, item.name);
                    return (
                      <article className="ev-card" key={item.key}>
                        <label className="ev-select" onClick={(e) => e.stopPropagation()}>
                          <input
                            type="checkbox"
                            checked={!!evChecked[item.key]}
                            onChange={(e) => setEvChecked((current) => ({ ...current, [item.key]: e.target.checked }))}
                            aria-label={`选择 ${item.typeLabel} 证据`}
                          />
                        </label>
                        <button
                          className="ev-card-media"
                          onClick={() => setEvSelected(item)}
                          aria-label={`查看 ${item.typeLabel} ${item.timeText || item.name}`}
                        >
                          {item.mediaKind === 'image'
                            ? <EvThumb url={url} token={settings.token} alt={item.name} />
                            : <div className="ev-video-ph"><span>▶</span><em>视频</em></div>}
                          <span className="ev-kind">{item.mediaKind === 'image' ? '图片' : '视频'}</span>
                        </button>
                        <div className="ev-card-body">
                          <div className="ev-card-title" title={item.name}>{item.typeLabel}</div>
                          <div className="ev-card-time">{item.timeText || item.name}</div>
                          <div className="ev-card-meta">
                            <span>{fmtSize(item.size)}</span>
                            <span>{item.name.split('.').pop()?.toUpperCase() || '—'}</span>
                          </div>
                          <div className="ev-card-actions">
                            <button className="btn tiny" onClick={() => setEvSelected(item)}>查看</button>
                            <button
                              className="btn tiny ghost"
                              disabled={downloading === item.key}
                              onClick={() => downloadEvidence(item)}
                            >
                              {downloading === item.key ? '下载中…' : '下载'}
                            </button>
                            {item.typeKey && (
                              <button
                                className="btn tiny ghost"
                                title={`查看 ${item.typeLabel} 告警记录`}
                                onClick={() => {
                                  const params = new URLSearchParams({ pipeline: sel, q: item.typeLabel });
                                  location.hash = '#/alerts?' + params.toString();
                                }}
                              >
                                告警
                              </button>
                            )}
                          </div>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </section>
            ))}
            </div>
            {filesHasMore && (
              <div className="ev-more">
                <button className="btn sm" onClick={() => loadEvidence(true)} disabled={filesLoading}>
                  {filesLoading ? '加载中…' : `加载更多（剩余 ${Math.max(0, filesTotal - files.length)}）`}
                </button>
              </div>
            )}
          </>
        )}
      </div>
      {evSelected && (
        <EvidenceModal
          item={evSelected}
          settings={settings}
          pipeline={sel}
          downloading={downloading === evSelected.key}
          onClose={() => setEvSelected(null)}
          onDownload={() => downloadEvidence(evSelected)}
        />
      )}
    </div>
  );
}

function EvThumb({ url, token, alt }: { url: string; token: string; alt: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [show, setShow] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === 'undefined') {
      setShow(true);
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        setShow(true);
        observer.disconnect();
      }
    }, { rootMargin: '240px' });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return (
    <div ref={ref} className="ev-thumb-wrap">
      {show ? <MediaImg url={url} token={token} alt={alt} className="ev-thumb-img" /> : <div className="ev-thumb-ph" />}
    </div>
  );
}

function EvidenceModal({ item, settings, pipeline, downloading, onClose, onDownload }: {
  item: EvItem; settings: ApiSettings; pipeline: string; downloading: boolean;
  onClose: () => void; onDownload: () => void;
}) {
  const url = api.evidenceFileUrl(settings, pipeline, item.dir_index, item.name);
  return (
    <div className="ev-modal-backdrop" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="ev-modal" role="dialog" aria-modal="true" aria-label={`${item.typeLabel} 证据`}>
        <div className="ev-modal-head">
          <div>
            <div className="ev-modal-title">{item.typeLabel}</div>
            <div className="ev-modal-sub">{item.timeText || item.name} · {fmtSize(item.size)}</div>
          </div>
          <button className="ev-modal-close" onClick={onClose} aria-label="关闭">×</button>
        </div>
        <div className="ev-modal-media">
          {item.mediaKind === 'video'
            ? <StreamVideo className="ev-modal-video" url={url} token={settings.token} />
            : <MediaImg className="ev-modal-img" url={url} token={settings.token} alt={item.name} />}
        </div>
        <div className="ev-modal-foot">
          <span className="ev-modal-name" title={item.name}>{item.name}</span>
          <button className="btn sm" onClick={onDownload} disabled={downloading}>
            {downloading ? '下载中…' : '下载'}
          </button>
          <button className="btn sm ghost" onClick={onClose}>关闭</button>
        </div>
      </div>
    </div>
  );
}

function EvidenceSkeleton() {
  return (
    <div className="ev-grid">
      {Array.from({ length: 6 }).map((_, index) => (
        <div className="ev-card ev-skeleton" key={index}>
          <div className="ev-sk-media" />
          <div className="ev-sk-body">
            <div className="ev-sk-line" />
            <div className="ev-sk-line short" />
            <div className="ev-sk-line tiny" />
          </div>
        </div>
      ))}
    </div>
  );
}
