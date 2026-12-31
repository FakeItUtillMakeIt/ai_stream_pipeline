import { forEachLimited, startPolling } from '../api/request';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ConfigConflict, ApiSettings, api, listPipelines, PipelineInfo, buildPipeline, startPipeline, stopPipeline } from '../api/client';
import { useRuntimeStats } from '../hooks/useRuntimeStats';
import { PipelineDoc, getPath, setPath, deletePath, Overrides, TemplateDef, detectOverrides } from '../types';
import { ensureInstanceSinkUrls } from '../graph/instanceUrls';
import { RULE_SCHEMA, defaultAlarmCode } from '../schema/ruleSchema';
import {
  ALERT_CATEGORIES, RULE_META, categoryLabel,
  canonicalRuleType, collectModelCapabilities, ruleUnavailableReason,
  severityTone,
} from '../schema/alertCatalog';
import { candidateImplRule, implRuleDisplayState } from './implRuleState';
import { LivePlayer } from './Media';
import PipelineDetails from './PipelineDetails';
import { alertsLink, detailsLink, parseRoute } from '../api/navigation';
import { deviceState, publicAddress, states } from '../api/deviceHealth';
import EditableCombo from './EditableCombo';

const SOURCE_TYPES = ['file_source', 'rtsp_source'];
const ruleLabel = (type: string) => RULE_SCHEMA[canonicalRuleType(type)]?.label || type;
// 与后端各规则构造函数默认值保持一致，用于输入框 placeholder
const ALERT_DURATION_DEFAULT: Record<string, number> = { climbing: 500, rising: 500, falling: 300 };
const alertDurationDefault = (type: string) => ALERT_DURATION_DEFAULT[canonicalRuleType(type)] ?? 1000;
const THRESH_KEYS = ['relation_threshold', 'conf_threshold', 'confidence_threshold', 'score_threshold'];
// 阈值滑条标签：按实际键名显示，避免把置信度阈值误标成关系分
const threshLabel = (key: string) => key === 'relation_threshold'
  ? '关系分阈值'
  : '置信度阈值';
const threshHint = (key: string) => key === 'relation_threshold'
  ? '关系模型给出的“儿童靠近边界”置信度下限，越高越严格'
  : '检测置信度下限，越高越严格';
// 常用摄像头预设（按需修改）；下拉里还会自动带上"模板自带地址"
const PRESET_SOURCE_URLS = [
  'rtsp://192.168.1.101:554/',
  'rtsp://192.168.1.102:554/',
  'rtsp://192.168.1.103:554/',
  'rtsp://192.168.1.104:554/',
];

interface CheckItem { key: string; label: string; level: 'ok' | 'warn' | 'err' | 'idle'; detail: string; }

interface Inst {
  id: string;
  info: PipelineInfo;
  doc?: PipelineDoc;
  revision?: string;
  template?: string;
  sourceUrl: string;
  rules: { type: string; params: Record<string, unknown> }[];
  push: boolean;
  loading: boolean;
  sc?: CheckItem[];
  scBusy?: boolean;
  last?: { ts: number; type: string; level: string; count24h: number };
}

interface EditState {
  mode: 'edit' | 'new';
  revision?: string;
  draft: PipelineDoc;        // 工作图（new=模板doc；edit=已载入管道doc）
  origId: string;            // 草稿来源的管道 ID
  ov: Overrides;             // 可改字段契约
  name: string;
  url: string;
  push: boolean;
  rules: { type: string; params: Record<string, unknown> }[];
  allRuleTypes: string[];    // 允许勾选的规则类型
}

const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));

// 从 doc 派生实施视图字段
function derive(doc: PipelineDoc) {
  const src = doc.graph.nodes.find((n) => SOURCE_TYPES.includes(n.type));
  const alert = doc.graph.nodes.find((n) => n.type === 'alert');
  const rules = (getPath(alert?.params || {}, 'rules') as any[]) || [];
  return {
    sourceUrl: String(src?.params?.url ?? ''),
    rules: rules.map((r) => ({ type: String(r.type), params: r.params || {} })),
    push: doc.graph.nodes.some((n) => n.type === 'rtmp_sink'),
  };
}

// 按 overrides 把编辑值注入回 doc
function applyOverrides(base: PipelineDoc, ov: Overrides, e: { url: string; push: boolean; rules: { type: string; params: Record<string, unknown> }[] }): PipelineDoc {
  const d = clone(base);
  const find = (id: string) => d.graph.nodes.find((n) => n.id === id);
  if (ov.source_url) {
    const n = find(ov.source_url.node);
    if (n) {
      // 模板里 path 是相对整条 pipeline 的 "params.url"；
      // 这里 base 已经是 node.params，需要去掉一层 params. 前缀。
      const path = ov.source_url.path.startsWith('params.')
        ? ov.source_url.path.slice('params.'.length)
        : ov.source_url.path;
      setPath(n.params, path, e.url);
    }
  }
  if (ov.alerts) { const n = find(ov.alerts.node); if (n) setPath(n.params, 'rules', e.rules); }
  if (ov.push && !e.push) {
    const sink = find(ov.push.node);
    if (sink) {
      const rm = sink.id;
      d.graph.nodes = d.graph.nodes.filter((x) => x.id !== rm);
      d.graph.edges = d.graph.edges.filter((x) => x.from !== rm && x.to !== rm);
    }
  }
  return d;
}

// 相对时间
function relTime(ts: number): string {
  if (!ts) return '';
  const d = Date.now() - ts;
  if (d < 60000) return '刚刚';
  if (d < 3600000) return Math.floor(d / 60000) + '分钟前';
  if (d < 86400000) return Math.floor(d / 3600000) + '小时前';
  return Math.floor(d / 86400000) + '天前';
}

// 卡片实时预览：进入视口才挂载 hls 播放器（视口天然限制并发），滚出即销毁
function CardPreview({ url }: { url: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [vis, setVis] = useState(false);
  const [ratio, setRatio] = useState('16 / 9');
  useEffect(() => {
    const el = ref.current; if (!el) return;
    const io = new IntersectionObserver(([e]) => setVis(e.isIntersecting), { threshold: 0.15 });
    io.observe(el); return () => io.disconnect();
  }, []);
  return (
    <div className="pcv" ref={ref} style={{ aspectRatio: ratio }}>
      {vis && url
        ? <LivePlayer url={url} compact onMeta={(m) => {
            if (m.width > 0 && m.height > 0) setRatio(`${m.width} / ${m.height}`);
          }} />
        : <div className="pcv-ph"><span className="pcv-play">▶</span><span>预览</span></div>}
    </div>
  );
}

export default function ImplConsole({ settings, setSettings, role, route, onDiagnose, onSelectionChange }: {
  settings: ApiSettings; setSettings: (s: ApiSettings) => void; role: 'dev' | 'impl' | 'anon' | 'unknown';
  route: ReturnType<typeof parseRoute>;
  onDiagnose: (() => void) | null;
  onSelectionChange: (id: string, uid?: string) => void;
}) {
  const [insts, setInsts] = useState<Inst[]>([]);
  const runtime = useRuntimeStats(settings);
  const [err, setErr] = useState('');
  const [operationError, setOperationError] = useState('');
  const [busy, setBusy] = useState<Record<string, string>>({});
  const [edit, setEdit] = useState<null | EditState>(null);
  const [today, setToday] = useState<number>();
  const [priority, setPriority] = useState(false);
  const [compact, setCompact] = useState(() => localStorage.getItem('compactCards') === 'true');
  const [menu, setMenu] = useState('');
  const [batchBusy, setBatchBusy] = useState(false);
  const [showAddress, setShowAddress] = useState(false);
  useEffect(() => { setShowAddress(false); }, [edit?.origId]);
  const [pickTpl, setPickTpl] = useState<{ name: string; version: string; description: string }[] | null>(null);
  const [viewMode, setViewMode] = useState<'card' | 'list'>(() => (localStorage.getItem('implViewMode') === 'list' ? 'list' : 'card'));
  const [templateFilter, setTemplateFilter] = useState('');
  const [fStatus, setFStatus] = useState('all');
  const [fPush, setFPush] = useState('all');        // all|on|off
  const [fQ, setFQ] = useState('');
  const [sel, setSel] = useState<Record<string, boolean>>({});
  useEffect(() => { localStorage.setItem('implViewMode', viewMode); }, [viewMode]);
  const sync = useMemo(() => ({
    active: false, pending: false, queued: false, batching: false, revisions: new Map<string, string>(),
  }), [settings.baseUrl, settings.token]);

  const loadTpls = async (): Promise<{ name: string; version: string; description: string }[] | null> => {
    const r = await api.templates(settings).catch(() => null);
    if (!sync.active) return null;
    if (!r?.ok) { setErr('模板列表加载失败，请检查服务连接'); return null; }
    const t = Array.isArray(r.json?.templates) ? r.json.templates : [];
    return t;
  };
  const fetchSc = async (id: string) => {
    setInsts((prev) => prev.map((p) => (p.id === id ? { ...p, scBusy: true } : p)));
    const r = await api.selfcheck(settings, id).catch(() => null);
    if (!sync.active) return;
    const sc: CheckItem[] = r?.ok && Array.isArray(r.json?.checks) ? r.json.checks
      : [{ key: 'api', label: '自检', level: 'warn', detail: '无法获取自检结果，请重试' }];
    setInsts((prev) => prev.map((p) => (p.id === id ? { ...p, sc, scBusy: false } : p)));
  };

  const applyList = async (probe = false) => {
    if (!sync.active) return;
    if (sync.batching) return;
    if (sync.pending) {
      if (probe) sync.queued = true;
      return;
    }
    sync.pending = true;
    try {
      const ps = await listPipelines(settings);
      if (!sync.active) return;
      setErr('');
      const ids = new Set(ps.map(p => p.id));
      for (const id of sync.revisions.keys()) if (!ids.has(id)) sync.revisions.delete(id);
      const changed = ps.filter(p => !p.config_revision || sync.revisions.get(p.id) !== p.config_revision);
      const reload = new Set(changed.map(p => p.id));
      setInsts(prev => {
        const byId = new Map(prev.map(p => [p.id, p]));
        return ps.map(info => {
          const old = byId.get(info.id);
          if (old && !reload.has(info.id)) return { ...old, info };
          // 旧服务不返回版本，定时重读时保留当前显示。
          if (old && !info.config_revision) return { ...old, info };
          return { id: info.id, info, sourceUrl: '', rules: [], push: false, loading: true };
        });
      });

      const summary = api.alertsStats(settings).then(r => {
        if (sync.active) setToday(r.ok ? r.json?.daily?.slice(-1)[0]?.count : undefined);
      }).catch(() => { if (sync.active) setToday(undefined); });
      const recent = api.alertsRecent(settings).then(r => {
        if (sync.active && r.ok && r.json) {
          setInsts(prev => prev.map(p => ({ ...p, last: r.json[p.id] })));
        }
      }).catch(() => {}); // 告警服务暂不可用时保留上次记录
      const configs = forEachLimited(changed, 4, async info => {
        if (!sync.active) return;
        const c = await api.getConfig(settings, info.id, true).catch(() => null);
        if (!sync.active) return;
        if (c?.ok && Array.isArray(c.json?.graph?.nodes)) {
          const doc: PipelineDoc = { id: info.id, graph: c.json.graph };
          const template = typeof c.json.template_name === 'string' ? c.json.template_name : undefined;
          if (template) doc.template_name = template;
          const revision = c.json.config_revision ?? info.config_revision;
          const fields = { template, doc, revision, ...derive(doc), loading: false };
          if (revision) sync.revisions.set(info.id, revision);
          setInsts(prev => prev.map(p => p.id === info.id ? { ...p, ...fields } : p));
        } else {
          sync.revisions.delete(info.id);
          setInsts(prev => prev.map(p => p.id === info.id ? { ...p, loading: false } : p));
        }
      });
      await Promise.all([recent, configs, summary]);
      if (probe && sync.active) {
        void forEachLimited(ps, 4, async info => { if (sync.active) await fetchSc(info.id); });
      }
    } catch (e: any) {
      if (sync.active) setErr('加载失败 ' + e.message);
    } finally {
      sync.pending = false;
      if (sync.queued && sync.active) {
        sync.queued = false;
        void applyList(true);
      }
    }
  };

  useEffect(() => {
    sync.active = true;
    sync.revisions.clear();
    setInsts([]);
    void applyList(true);
    const stop = startPolling(() => applyList(false), 6000, false);
    return () => { sync.active = false; stop(); };
  }, [sync]);

  const setB = (id: string, v: string) => setBusy((b) => ({ ...b, [id]: v }));

  const runOperation = async (id: string, kind: string, action: () => Promise<void>) => {
    setB(id, kind);
    setOperationError('');
    try {
      await action();
      return true;
    } catch (e: any) {
      const hint = e instanceof ConfigConflict ? '。当前输入已保留，请核对后关闭并重新打开配置。' : '';
      setOperationError(`${id} · ${e.message}${hint}`);
      return false;
    } finally {
      setB(id, '');
      void applyList(true);
    }
  };
  const doStart = (id: string) => runOperation(id, 'start', () => startPipeline(settings, id));
  const doStop = (id: string) => runOperation(id, 'stop', () => stopPipeline(settings, id));
  const doDel = (id: string, confirmed = false) => {
    if (!confirmed && !window.confirm(`删除 ${id}？`)) return;
    return runOperation(id, 'del', async () => {
      const r = await api.del(settings, id);
      if (!r.ok) throw new Error(r.json?.error || `删除失败 (HTTP ${r.status})`);
    });
  };
  const doBuild = async (i: Inst, start = true) => {
    const doc = i.doc;
    if (!doc) return;
    return runOperation(i.id, 'build', async () => {
      await buildPipeline(settings, doc, true, { expected_revision: i.revision });
      if (start) await startPipeline(settings, i.id);
    });
  };

  const openEdit = (i: Inst) => {
    setOperationError('');
    const doc = i.doc || { id: i.id, graph: { nodes: [], edges: [] } };
    const ov = detectOverrides(doc);
    const allRuleTypes = ov.alerts?.types || i.rules.map((r) => r.type);
    setEdit({ mode: 'edit', revision: i.revision, draft: clone(doc), origId: i.id, ov, name: i.id, url: i.sourceUrl, push: i.push, rules: clone(i.rules), allRuleTypes });
  };
  const copyDevice = (i: Inst) => {
    if (!i.doc) return;
    const draft = clone(i.doc);
    const ov = detectOverrides(draft);
    let name = i.id + '_copy';
    for (let n = 2; insts.some(row => row.id === name); n++) name = i.id + '_copy' + n;
    setMenu('');
    setOperationError('');
    setEdit({ mode: 'new', draft, origId: i.id, ov, name, url: i.sourceUrl, push: i.push,
      rules: clone(i.rules), allRuleTypes: ov.alerts?.types || i.rules.map(r => r.type) });
  };
  const startNewFromTemplate = (tpl: TemplateDef) => {
    setOperationError('');
    const doc = { ...tpl.doc, template_name: tpl.name }; const dv = derive(doc); const ov = tpl.overrides || {};
    const allRuleTypes = ov.alerts?.types || dv.rules.map((r) => r.type);
    let name = tpl.name; let n = 1; while (insts.some((i) => i.id === name)) { n++; name = tpl.name + '_' + n; }
    setEdit({ mode: 'new', draft: clone(doc), origId: doc.id, ov, name, url: dv.sourceUrl, push: dv.push, rules: clone(dv.rules), allRuleTypes });
  };
  const pickTemplate = async (name: string) => {
    const r = await api.templateGet(settings, name).catch(() => null);
    if (!r?.ok || !r.json?.doc?.graph) { setErr('读取模板失败: ' + name); return; }
    startNewFromTemplate(r.json as TemplateDef);
  };
  const openNew = async () => {
    const t = await loadTpls();
    if (!t) return;
    if (t.length === 0) { setErr('模板库为空，请先在研发模式「发布为模板」'); return; }
    if (t.length === 1) { pickTemplate(t[0].name); return; }
    setPickTpl(t);
  };

  const saveEdit = async () => {
    if (!edit) return;
    const caps = collectModelCapabilities(edit.draft.graph.nodes, edit.draft.graph.edges);
    const blocked = edit.rules
      .map((r) => ({ type: r.type, reason: ruleUnavailableReason(r.type, caps, r.params) }))
      .filter((x) => !!x.reason);
    if (blocked.length) {
      setOperationError('存在未绑定模型的告警项，不能保存：' +
        blocked.map((x) => `${ruleLabel(x.type)}（${x.reason}）`).join('；'));
      return;
    }
    const finalUrl = edit.url.trim();
    if (edit.ov.source_url && !finalUrl) {
      setOperationError('拉流地址不能为空');
      return;
    }
    let doc = applyOverrides(edit.draft, edit.ov, { ...edit, url: finalUrl });
    // 只替换推流和播放地址的流名，保留拉流地址、主机名和鉴权参数。
    if (edit.mode === 'new') doc.id = edit.name.trim();
    ensureInstanceSinkUrls(doc, doc.id);
    if (edit.mode === 'new' && insts.some(i => i.id === doc.id)) {
      setOperationError('该设备名称已存在，请换一个名称');
      return;
    }
    const replace = edit.mode === 'edit';
    await runOperation(doc.id, 'build', async () => {
      const revision = await buildPipeline(settings, doc, replace, {
        expected_revision: replace ? edit.revision : '',
      });
      // 构建成功后按已有实例重试。等待期间若用户切换或修改了表单，保留新内容。
      const built: EditState = { ...edit, mode: 'edit', revision, origId: doc.id, draft: doc };
      setEdit((current) => current === edit ? built : current);
      await startPipeline(settings, doc.id);
      setEdit((current) => current === built ? null : current);
    });
  };

  const toggleRule = (type: string) => {
    if (!edit) return;
    const on = !!edit.rules.find((r) => r.type === type);
    if (!on) {
      const candidate = candidateImplRule(edit, type);
      const reason = ruleUnavailableReason(type,
        collectModelCapabilities(edit.draft.graph.nodes, edit.draft.graph.edges),
        candidate.params);
      if (reason) {
        setErr(`不能开启「${ruleLabel(type)}」：${reason}`);
        return;
      }
    }
    setEdit((e) => {
      if (!e) return e;
      if (e.rules.find((r) => r.type === type)) return { ...e, rules: e.rules.filter((r) => r.type !== type) };
      return { ...e, rules: [...e.rules, candidateImplRule(e, type)] };
    });
  };
  const setThreshold = (type: string, val: number) => {
    setEdit((e) => {
      if (!e) return e;
      return { ...e, rules: e.rules.map((r) => { if (r.type !== type) return r; const p = { ...r.params }; const k = THRESH_KEYS.find((x) => typeof p[x] === 'number'); if (k) p[k] = val; return { ...r, params: p }; }) };
    });
  };
  // 通用规则参数写入；空值/NaN 视为删除（使用后端默认）
  const setRuleParam = (type: string, key: string, val: unknown) => {
    setEdit((e) => {
      if (!e) return e;
      return { ...e, rules: e.rules.map((r) => {
        if (r.type !== type) return r;
        const p = { ...r.params };
        if (val === undefined || val === '' || (typeof val === 'number' && Number.isNaN(val))) delete p[key];
        else p[key] = val;
        return { ...r, params: p };
      }) };
    });
  };

  // 按类别覆盖检测置信度：直接写入 draft 的 detector_config.class_thresholds，
  // 保存时随 draft 一起 build(replace)+start 生效。
  const setClassThreshold = (nodeId: string, cls: string, val: number | undefined) => {
    setEdit((e) => {
      if (!e) return e;
      const draft = clone(e.draft);
      const node = draft.graph.nodes.find((n) => n.id === nodeId);
      if (!node) return e;
      const path = 'detector_config.class_thresholds';
      const cur = { ...((getPath(node.params, path) as Record<string, number>) || {}) };
      if (val === undefined || Number.isNaN(val)) delete cur[cls];
      else cur[cls] = val;
      if (Object.keys(cur).length) setPath(node.params, path, cur);
      else deletePath(node.params, path);
      return { ...e, draft };
    });
  };


  const current = insts.find(i => i.id === route.id);
  const health = (i: Inst) => deviceState(i.info, runtime.pipelines[i.id]);
  const count = (state: string) => insts.filter(i => health(i) === state).length;
  const issue = (i: Inst) => ['failed', 'recovery', 'unknown'].includes(health(i));
  const query = fQ.trim().toLowerCase();
  const templates = Array.from(new Set(insts.map(i => i.template).filter((v): v is string => !!v)));
  const shown = insts.filter(i => {
    if (templateFilter && i.template !== templateFilter) return false;
    if (fStatus === 'issues' ? !issue(i) : fStatus !== 'all' && health(i) !== fStatus) return false;
    if (fPush !== 'all' && (fPush === 'on') !== i.push) return false;
    return [i.id, publicAddress(i.sourceUrl), i.template].some(v => v?.toLowerCase().includes(query));
  });
  if (priority) shown.sort((a, b) => Number(issue(b)) - Number(issue(a)));
  // 即使自动刷新改变了筛选结果，也只允许操作屏幕上仍然选中的设备。
  const selected = shown.filter(i => Object.hasOwnProperty.call(sel, i.id) && sel[i.id]);
  const allSel = shown.length > 0 && selected.length === shown.length;
  useEffect(() => { setSel({}); }, [fStatus, fPush, fQ, templateFilter, sync]);
  useEffect(() => {
    if (route.selectFirst && insts.length) location.replace(detailsLink(insts[0].id, route.detail));
  }, [route, insts]);

  const bulk = async (kind: 'build' | 'start' | 'stop' | 'del') => {
    const jobs = selected.filter(i => !busy[i.id] && (kind === 'stop' ? i.info.running
      : kind === 'build' ? !!i.doc : !i.info.running));
    if (batchBusy || !jobs.length) return;
    const label = { build: '重建并启动', start: '启动', stop: '停止', del: '删除' }[kind];
    if (!window.confirm(`确认${label}以下 ${jobs.length} 路设备？\n${jobs.map(i => i.id).join('、')}`)) return;
    sync.batching = true;
    setBatchBusy(true);
    const failures: string[] = [];
    try {
      for (const i of jobs) {
        if (!sync.active) break;
        const done = kind === 'stop' ? await doStop(i.id) : kind === 'start' ? await doStart(i.id)
          : kind === 'build' ? await doBuild(i) : await doDel(i.id, true);
        if (!done) failures.push(i.id);
      }
      if (failures.length) setOperationError('以下设备操作失败，请查看日志 · ' + failures.join('、'));
    } finally {
      sync.batching = false;
      setSel({});
      setBatchBusy(false);
      void applyList(true);
    }
  };

  const badge = (i: Inst) => <span className={'device-badge ' + health(i)}
    title={publicAddress(i.info.last_error || runtime.pipelines[i.id]?.stream?.detail || '')}>
    {busy[i.id] ? '处理中' : states[health(i)]}
  </span>;
  const checkbox = (i: Inst) => <input type="checkbox" checked={sel[i.id] === true} aria-label={`选择 ${i.id}`}
    onChange={e => { const checked = e.currentTarget.checked; setSel(s => ({ ...s, [i.id]: checked })); }} />;
  const actions = (i: Inst) => <div className="device-actions">
    <a className="btn sm primary" href={detailsLink(i.id)}>详情</a>
    <button className="btn sm" onClick={() => openEdit(i)} disabled={!i.doc || !!busy[i.id] || batchBusy}>配置</button>
    <button className="btn sm" disabled={!!busy[i.id] || batchBusy}
      onClick={() => i.info.running ? doStop(i.id) : doStart(i.id)}>
      {i.info.running ? '停止' : '启动'}
    </button>
    <button className="btn sm" aria-label={i.id + ' 更多操作'} aria-expanded={menu === i.id}
      onClick={() => setMenu(menu === i.id ? '' : i.id)}>更多</button>
    {menu === i.id && <div className="device-extra">
      <button className="btn sm" disabled={!i.doc || batchBusy} onClick={() => copyDevice(i)}>复制设备</button>
      <a href={detailsLink(i.id, 'metrics')}>性能指标</a>
      <a href={detailsLink(i.id, 'logs')}>日志</a>
      <a href={alertsLink(i.id, 'evidence')}>证据库</a>
      {i.info.running ? <button className="btn sm" disabled={!!busy[i.id] || batchBusy}
        onClick={() => window.confirm('确认重启 ' + i.id + '？') && runOperation(i.id, 'restart', async () => {
          await stopPipeline(settings, i.id);
          await startPipeline(settings, i.id);
        })}>重启</button>
        : <button className="btn sm danger" disabled={!!busy[i.id] || batchBusy} onClick={() => doDel(i.id)}>删除</button>}
    </div>}
  </div>;
  const performance = (i: Inst) => {
    const rt = i.info.running ? runtime.pipelines[i.id] : undefined;
    const fps = rt?.mediaFps ?? rt?.sourceFps;
    return <div className="device-performance" title={rt?.stream?.detail}>
      <span>视频 <b>{fps?.toFixed(1) ?? '—'}</b> FPS</span>
      <span>AI <b>{rt?.aiFps?.toFixed(1) ?? '—'}</b> FPS</span>
      {rt?.stream && <span className={rt.stream.ok ? 'ok' : 'warn'}>{rt.stream.label}</span>}
      {rt?.encoder && i.push && rt.encoder !== 'unknown' &&
        <span>{rt.encoder === 'hw' ? '硬编' : rt.encoder === 'soft-fallback' ? '软编降级' : '软编'}</span>}
      {rt?.latency != null && <span title="各节点平均处理延迟的最大值">最慢节点 {rt.latency.toFixed(1)} ms</span>}
      {rt?.loss != null && <span>累计丢包 {rt.loss.toFixed(2)}%</span>}
      {!!rt?.retries && <span>重连 {rt.retries} 次</span>}
    </div>;
  };
  const recent = (i: Inst) => <a className={'device-event' + (i.last ? ' hot' : '')} href={detailsLink(i.id, 'alerts')}>
    {i.last ? `${i.last.type} · ${relTime(i.last.ts)} · 24h ${i.last.count24h} 条` : '关联告警'}
  </a>;
  const checks = (i: Inst) => <div className="impl-diagbox">
    <div className="impl-diagitem"><b>设备自检</b>
      <button className="btn sm" disabled={i.scBusy} onClick={() => fetchSc(i.id)}>重新自检</button></div>
    {i.sc?.map((x, k) => <div key={k} className="impl-diagitem"><span className={'impl-dot ' + x.level} />
      <span className="idi-label">{x.label}</span><span className="idi-val">{publicAddress(x.detail)}</span></div>)}
  </div>;

  const editCaps = edit ? collectModelCapabilities(edit.draft.graph.nodes, edit.draft.graph.edges) : null;
  const editDetNodes = edit ? edit.draft.graph.nodes.filter((n) => n.type === 'detection_infer') : [];
  const allRuleTypes = edit ? Array.from(new Set(edit.allRuleTypes)) : [];
  const ruleGroups = edit
    ? ALERT_CATEGORIES
        .map((cat) => ({
          cat,
          types: allRuleTypes
            .filter((t) => RULE_META[canonicalRuleType(t)]?.category === cat.id)
            .sort((a, b) => a.localeCompare(b)),
        }))
        .filter((g) => g.types.length)
    : [];
  const unknownRuleTypes = allRuleTypes.filter((t) => !RULE_META[canonicalRuleType(t)]);
  const roleStatus = editCaps ? [
    { role: 'person_behavior_det', label: '9cls' },
    { role: 'action', label: 'action' },
    { role: 'scene_det', label: 'scene' },
    { role: 'relation', label: 'relation' },
    { role: 'boundary_det', label: 'boundary' },
  ] : [];

  const renderImplRule = (t: string) => {
    if (!edit) return null;
    const { on, rule, reason } = implRuleDisplayState(edit, t, editCaps);
    const tk = rule ? THRESH_KEYS.find((x) => typeof rule.params[x] === 'number') : undefined;
    const dur = rule?.params?.alert_duration_ms;
    const code = rule?.params?.alarm_code;
    const meta = RULE_META[canonicalRuleType(t)];
    return (
      <div key={t} className={'impl-rule' + (on ? '' : ' locked') + (reason && !on ? ' unavailable' : '')}>
        <div className="impl-rule-head">
          <span className="impl-rn">
            {ruleLabel(t)}
            {meta && <span className="rule-cat">{categoryLabel(meta.category)}</span>}
            {meta && <span className={'sev-badge ' + severityTone(meta.severity)}>{meta.severity}</span>}
            <div className="impl-rt">{t}{on ? '' : '（关）'}{reason ? ` · ${reason}` : ''}</div>
          </span>
          <span
            className={'impl-chip' + (on ? ' on' : '') + (reason && !on ? ' off-disabled' : '')}
            title={reason && !on ? reason : undefined}
            style={{ cursor: reason && !on ? 'not-allowed' : 'pointer' }}
            onClick={() => toggleRule(t)}
          >
            {reason && !on ? '不可用' : (on ? '开' : '关')}
          </span>
        </div>
        {on && (
          <div className="impl-rule-cfg">
            {tk && (
              <label className="impl-cfg">
                <span title={threshHint(tk)}>{threshLabel(tk)}</span>
                <input type="range" min={0} max={1} step={0.05}
                  title={threshHint(tk)}
                  value={Number(rule!.params[tk]) || 0}
                  onChange={(e) => setThreshold(t, Number(e.target.value))} />
                <code>{Number(rule!.params[tk]).toFixed(2)}</code>
              </label>
            )}
            <label className="impl-cfg">
              <span>确认时长</span>
              <input type="number" min={0} step={100}
                value={dur === undefined || dur === null ? '' : String(dur)}
                placeholder={`默认 ${alertDurationDefault(t)}`}
                onChange={(e) => setRuleParam(t, 'alert_duration_ms', e.target.value === '' ? undefined : Number(e.target.value))} />
              <span className="impl-unit">ms</span>
            </label>
            <label className="impl-cfg">
              <span title="report 上报的 alert.alarm_code">告警代码</span>
              <input type="number" min={0} step={1}
                value={code === undefined || code === null ? '' : String(code)}
                placeholder={`默认 ${defaultAlarmCode(t)}`}
                onChange={(e) => setRuleParam(t, 'alarm_code', e.target.value === '' ? undefined : Number(e.target.value))} />
            </label>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
    <div className={'impl' + (compact ? ' compact' : '')}>
      <div className="impl-top">
        <span className="impl-brand">设备管理</span>
        <span className="impl-sub">每 6 秒同步</span>
        <div className="spacer" />
        <div className="seg">
          <button className={viewMode === 'card' ? 'on' : ''} onClick={() => setViewMode('card')}>卡片</button>
          <button className={viewMode === 'list' ? 'on' : ''} onClick={() => setViewMode('list')}>列表</button>
        </div>
        <button className="btn sm" onClick={() => applyList(true)}>服务器同步</button>
        <button className="btn sm primary" onClick={openNew}>＋ 新增设备</button>
        {settings.token && <button className="btn sm ghost" onClick={() => setSettings({ ...settings, token: '' })}>退出</button>}
      </div>
      {err && <div role="alert" className="impl-err">{publicAddress(err)}</div>}
      {!edit && operationError && <div role="alert" className="impl-err">{publicAddress(operationError)}</div>}
      <div className="device-summary">
        <button aria-pressed={fStatus === 'all'} onClick={() => setFStatus('all')}>接入设备<b>{insts.length}</b></button>
        {Object.entries(states).map(([key, label]) => (
          ['pending','unknown'].includes(key) && !count(key) && fStatus !== key ? null :
          <button key={key} className={key} aria-pressed={fStatus === key}
            onClick={() => setFStatus(fStatus === key ? 'all' : key)}>{label}<b>{count(key)}</b></button>
        ))}
        <a href={alertsLink('', 'records') + '?range=today'}>今日告警<b>{today ?? '—'}</b></a>
      </div>
      <div className="impl-filter">
        <input className="impl-fq" placeholder="搜索设备、地址或模板" value={fQ} onChange={e => setFQ(e.target.value)} />
        <select aria-label="设备状态" value={fStatus} onChange={e => setFStatus(e.target.value)}>
          <option value="all">全部状态</option>
          <option value="issues">仅看异常与待确认</option>
          {Object.entries(states).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
        {(templates.length > 0 || templateFilter) && <select aria-label="设备模板" value={templateFilter}
          onChange={e => setTemplateFilter(e.target.value)}>
          <option value="">全部模板</option>
          {templates.map(name => <option key={name} value={name}>{name}</option>)}
        </select>}
        <select aria-label="推流状态" value={fPush} onChange={e => setFPush(e.target.value)}>
          <option value="all">全部推流</option><option value="on">已配置推流</option><option value="off">无推流</option>
        </select>
        <label><input type="checkbox" checked={priority} onChange={e => setPriority(e.target.checked)} />异常优先</label>
        {viewMode === 'card' && <label><input type="checkbox" checked={compact} onChange={e => {
          setCompact(e.target.checked); localStorage.setItem('compactCards', String(e.target.checked));
        }} />紧凑模式</label>}
        <div className="spacer" />
        {runtime.error && <span className="warn">指标暂不可用</span>}
        <label><input type="checkbox" checked={allSel} disabled={!shown.length}
          onChange={e => setSel(e.target.checked ? Object.fromEntries(shown.map(i => [i.id, true])) : {})} />全选当前 {shown.length} 路</label>
      </div>
      {!shown.length ? <div className="impl-empty">{insts.length ? '没有匹配设备，请调整筛选条件' : '暂无设备，可从模板新增设备'}</div>
        : viewMode === 'card' ? <div className="impl-grid">
          {shown.map(i => <article key={i.id} className={'impl-card state-' + health(i)}>
            <div className="impl-ch">{checkbox(i)}
              <a className="impl-name" href={detailsLink(i.id)} title={i.id}>{i.id}</a>
              {badge(i)}
            </div>
            {i.info.running && i.info.play_url && !compact &&
              <a href={detailsLink(i.id)} aria-label={'放大查看 ' + i.id}><CardPreview url={route.id ? '' : i.info.play_url} /></a>}
            <div className="impl-cb">
              {i.info.last_error && <span className="warn">{publicAddress(i.info.last_error)}</span>}
              {!compact && <>
                <span className="impl-url">{i.loading ? '载入中…' : publicAddress(i.sourceUrl) || '未配置输入地址'}</span>
                <div className="impl-chips">
                  {i.template && <span className="impl-chip">{i.template}</span>}
                  {i.rules.map((r, k) => <span key={k} className="impl-chip on">{ruleLabel(r.type)}</span>)}
                  <span className="impl-chip">{i.push ? '已配置推流' : '无推流'}</span>
                </div>
              </>}
              {performance(i)}
              <div className="device-links">{recent(i)}
                <a href={detailsLink(i.id)} className="impl-dots" aria-label="查看自检">
                  自检 {i.sc?.map((x, k) => <span key={k} className={'impl-m ' + x.level}
                    title={x.label + ' · ' + publicAddress(x.detail)} />)}
                </a>
              </div>
            </div>
            <footer className="impl-cf">{actions(i)}</footer>
          </article>)}
        </div> : <div className="impl-list">
          <table className="iltbl"><thead><tr>
            <th>设备</th><th>状态</th><th>拉流地址 / 告警项</th><th>运行指标</th><th>告警</th><th>操作</th>
          </tr></thead>
            <tbody>{shown.map(i => <tr key={i.id} className={issue(i) ? 'bad' : ''}>
              <td>{checkbox(i)} <a href={detailsLink(i.id)}>{i.id}</a></td>
              <td>{badge(i)}</td>
              <td><span className="impl-url">{publicAddress(i.sourceUrl) || '—'}</span>
                <div>{i.rules.map(r => ruleLabel(r.type)).join(' · ')}</div></td>
              <td>{performance(i)}</td>
              <td>{recent(i)}</td>
              <td>{actions(i)}</td>
            </tr>)}</tbody>
          </table>
        </div>}
      {selected.length > 0 && (
        <fieldset className="ilbulk" disabled={batchBusy}>
          <span>已选 <b>{selected.length}</b> 项</span>
          <button className="btn sm" disabled={!selected.some(i => i.doc)} onClick={() => bulk('build')}>重建并启动</button>
          <button className="btn sm" disabled={!selected.some(i => !i.info.running)} onClick={() => bulk('start')}>批量启动</button>
          <button className="btn sm" disabled={!selected.some(i => i.info.running)} onClick={() => bulk('stop')}>批量停止</button>
          <button className="btn sm danger" disabled={!selected.some(i => !i.info.running)} onClick={() => bulk('del')}>删除未运行设备</button>
          <button className="btn sm ghost" onClick={() => setSel({})}>取消选择</button>
        </fieldset>
      )}


      {pickTpl && (
        <>
          <div className="impl-mask" onClick={() => setPickTpl(null)} />
          <div className="impl-picker">
            <div className="impl-dh"><span className="impl-name">选择模板</span><div className="spacer" /><button className="btn sm ghost" onClick={() => setPickTpl(null)}>✕</button></div>
            <div className="impl-pkbody">
              {pickTpl.map((t) => (
                <div key={t.name} className="impl-pkitem" onClick={() => { pickTemplate(t.name); setPickTpl(null); }}>
                  <div className="impl-pkname">{t.name} <span className="impl-pkver">v{t.version || '1'}</span></div>
                  {t.description && <div className="impl-pkmeta"><span>{t.description}</span></div>}
                </div>
              ))}
            </div>
            <div className="impl-hint" style={{ padding: '0 16px 12px' }}>选择模板实例化一路，再填拉流地址/告警/推流即可新增。</div>
          </div>
        </>
      )}

      {edit && (
        <>
          <div className="impl-mask" onClick={() => setEdit(null)} />
          <div className="impl-drawer">
            <div className="impl-dh">
              <span className="impl-name">{edit.mode === 'new' ? '新增一路' : '配置 · ' + edit.name}</span>
              <div className="spacer" /><button className="btn sm ghost" onClick={() => setEdit(null)}>✕</button>
            </div>
            <div className="impl-db">
              {edit.mode === 'new' && (
                <div className="impl-field"><label>实例名称(管道 id)</label>
                  <input type="text" value={edit.name} onChange={(e) => setEdit({ ...edit, name: e.target.value })} />
                  <div className="impl-hint">以「{edit.origId}」为基础创建。请核对拉流地址，RTMP 和标准 HLS 路径会使用新的实例名。</div></div>
              )}
              {edit.ov.source_url && (
                <div className="impl-field"><label>{edit.ov.source_url.label || '拉流地址'}</label>
                  {(() => {
                    const tplUrl = derive(edit.draft).sourceUrl;
                    const opts = Array.from(new Set(
                      [tplUrl, ...PRESET_SOURCE_URLS].filter((u): u is string => !!u),
                    ));
                    return (
                      <>
                        {!showAddress && publicAddress(edit.url) !== edit.url
                          ? <div className="masked-address">{publicAddress(edit.url)}
                              <button className="btn sm" onClick={() => setShowAddress(true)}>显示并编辑</button>
                            </div>
                          : <EditableCombo
                          value={edit.url}
                          options={showAddress ? opts : opts.filter(url => publicAddress(url) === url)}
                          placeholder={publicAddress(tplUrl) || 'rtsp://user:pass@192.168.1.101:554/stream'}
                          onChange={(url) => setEdit({ ...edit, url })}
                        />}
                        <div className="impl-hint">可直接输入任意 RTSP/HTTP 地址；点击右侧箭头选择常用预设。</div>
                      </>
                    );
                  })()}
                </div>
              )}

              {edit.ov.alerts && (
                <div className="impl-field"><label>{edit.ov.alerts.label || '告警项'}</label>
                  {editCaps && (
                    <div className="impl-model-row">
                      {roleStatus.map((r) => {
                        const ok = editCaps.roles.has(r.role);
                        return (
                          <span key={r.role} className={'impl-model-chip' + (ok ? ' on' : ' off')} title={r.role}>
                            {r.label} {ok ? '✓' : '✗'}
                          </span>
                        );
                      })}
                    </div>
                  )}
                  {ruleGroups.map(({ cat, types }) => {
                    const available = editCaps ? types.filter((t) =>
                      !implRuleDisplayState(edit, t, editCaps).reason).length : types.length;
                    return (
                      <div className="impl-rule-group" key={cat.id}>
                        <div className="impl-rule-group-head">
                          <span>{cat.label}</span>
                          <span className="impl-rule-group-sub">{available}/{types.length} 可用</span>
                        </div>
                        {types.map((t) => renderImplRule(t))}
                      </div>
                    );
                  })}
                  {unknownRuleTypes.length > 0 && (
                    <div className="impl-rule-group">
                      <div className="impl-rule-group-head"><span>未分类</span></div>
                      {unknownRuleTypes.map((t) => renderImplRule(t))}
                    </div>
                  )}
                  <div className="impl-hint">未绑定对应模型的告警项不可开启；确认时长留空=规则默认（动作类 500/跌倒 300/其它 1000ms）；告警代码留空=类型默认编号；关系分阈值越高越严格。区域/类别等由模板锁定，如需增改请回研发模式。</div>
                </div>
              )}

              {editDetNodes.length > 0 && (
                <div className="impl-field"><label>检测置信度（按类别）</label>
                  {editDetNodes.map((n) => {
                    const conf = Number(getPath(n.params, 'detector_config.conf_threshold') ?? 0.25);
                    const names = (getPath(n.params, 'detector_config.model_class_names') as string[] | undefined) || [];
                    const th = (getPath(n.params, 'detector_config.class_thresholds') as Record<string, number> | undefined) || {};
                    // 已配置但不在 model_class_names 里的键也展示出来，便于清理
                    const rows = Array.from(new Set([...names, ...Object.keys(th)]));
                    return (
                      <div className="impl-rule-group" key={n.id}>
                        <div className="impl-rule-group-head">
                          <span>{n.id}</span>
                          <span className="impl-rule-group-sub">全局 {conf}</span>
                        </div>
                        {rows.length === 0 && (
                          <div className="impl-hint">该检测节点未配置类别名（model_class_names），无法按类别设置。</div>
                        )}
                        {rows.map((cls) => (
                          <label className="impl-cfg impl-cfg-det" key={cls}>
                            <span>{cls}</span>
                            <input type="number" min={0} max={1} step={0.05}
                              placeholder={`全局 ${conf}`}
                              value={th[cls] === undefined ? '' : String(th[cls])}
                              onChange={(e) => setClassThreshold(n.id, cls, e.target.value === '' ? undefined : Number(e.target.value))} />
                            <span className="impl-unit">留空=全局</span>
                          </label>
                        ))}
                      </div>
                    );
                  })}
                  <div className="impl-hint">按类别覆盖检测置信度，保存并重建后生效；未填写的类别使用全局阈值。</div>
                </div>
              )}

              {edit.ov.push && (
                <div className="impl-field"><label>{edit.ov.push.label || '是否推流'}</label>
                  <span className={'impl-sw big' + (edit.push ? ' on' : '')} onClick={() => setEdit({ ...edit, push: !edit.push })}>{edit.push ? '开（连接 RTMP，可实时预览）' : '关'}</span>
                  <div className="impl-hint">关闭则移除 RTMP 节点、不生成播放地址；仅保留证据。</div></div>
              )}

              <div className="impl-locknote">🔒 未在本模板「可改字段」中开放的参数（节点拓扑/模型/融合/上报）均锁定，实施页不可修改。</div>
            </div>
            {operationError && <div className="impl-err">{publicAddress(operationError)}</div>}
            <div className="impl-df">
              <button className="btn" onClick={() => setEdit(null)}>取消</button>
              <div className="spacer" />
              <button className="btn primary" onClick={saveEdit} disabled={!edit.name.trim() || !!busy[edit.name.trim()]}>保存并重建</button>
            </div>
          </div>
        </>
      )}
    </div>
    {route.id && <PipelineDetails settings={settings} route={route} pipelines={insts.map(i => i.info)}
      runtime={runtime.pipelines[route.id]} scoped={role !== 'dev'} pending={batchBusy || !!busy[route.id]}
      error={publicAddress(err || operationError)} onSelectionChange={onSelectionChange} onDiagnose={onDiagnose}
      onToggle={() => current?.info.running ? doStop(route.id) : doStart(route.id)}>
      {current && checks(current)}
    </PipelineDetails>}
    </>
  );
}
