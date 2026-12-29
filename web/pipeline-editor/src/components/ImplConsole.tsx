import { forEachLimited } from '../api/request';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ApiSettings, api, listPipelines, PipelineInfo, buildPipeline, startPipeline, stopPipeline } from '../api/client';
import { useRuntimeStats, utilizationText, EncoderBadge } from '../hooks/useRuntimeStats';
import { PipelineDoc, getPath, setPath, deletePath, Overrides, TemplateDef, detectOverrides } from '../types';
import { ensureInstanceSinkUrls } from '../graph/instanceUrls';
import { RULE_SCHEMA, defaultAlarmCode } from '../schema/ruleSchema';
import {
  ALERT_CATEGORIES, RULE_META, categoryLabel,
  collectModelCapabilities, ruleUnavailableReason, severityTone,
} from '../schema/alertCatalog';
import { LivePlayer } from './Media';
import LogViewer from './LogViewer';
import EditableCombo from './EditableCombo';

const SOURCE_TYPES = ['file_source', 'rtsp_source'];
const ruleLabel = (type: string) => RULE_SCHEMA[type]?.label || type;
// 与后端各规则构造函数默认值保持一致，用于输入框 placeholder
const ALERT_DURATION_DEFAULT: Record<string, number> = { climbing: 500, rising: 500, falling: 300 };
const alertDurationDefault = (type: string) => ALERT_DURATION_DEFAULT[type] ?? 1000;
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
  baseDoc?: PipelineDoc;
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
  draft: PipelineDoc;        // 工作图（new=模板doc；edit=已载入管道doc）
  origId: string;            // draft 原 id（new 时用于替换 url 里的实例名）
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

// 用新 id 克隆：替换 id + 各 URL 里出现的旧 id
function reId(doc: PipelineDoc, newId: string, oldId: string): PipelineDoc {
  const d = clone(doc); d.id = newId;
  if (oldId) {
    const rep = (s: string) => s.split(oldId).join(newId);
    for (const n of d.graph.nodes) {
      for (const k of ['url', 'output_url', 'play_url']) {
        if (typeof (n.params as any)[k] === 'string') (n.params as any)[k] = rep((n.params as any)[k]);
      }
    }
  }
  // 模板里的推流地址不一定含旧 id；必须按新实例名生成独立 stream key，
  // 否则所有实例都会推到同一个 RTMP/HLS 地址，预览只剩最后一路。
  return ensureInstanceSinkUrls(d, newId);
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

export default function ImplConsole({ settings, setSettings, role, onOpenPreview, onOpenAlerts, onBackToDev }: {
  settings: ApiSettings; setSettings: (s: ApiSettings) => void; role: 'dev' | 'impl' | 'anon' | 'unknown';
  onOpenPreview: (id: string, tab?: 'preview' | 'evidence' | 'metrics') => void; onOpenAlerts: (id?: string) => void; onBackToDev: () => void;
}) {
  const [insts, setInsts] = useState<Inst[]>([]);
  const runtime = useRuntimeStats(settings);
  const [err, setErr] = useState('');
  const [operationError, setOperationError] = useState('');
  const [busy, setBusy] = useState<Record<string, string>>({});
  const [edit, setEdit] = useState<null | EditState>(null);
  const [openDiag, setOpenDiag] = useState<Record<string, boolean>>({});
  const [tpls, setTpls] = useState<{ name: string; version: string; description: string }[]>([]);
  const [pickTpl, setPickTpl] = useState<{ name: string; version: string; description: string }[] | null>(null);
  const [viewMode, setViewMode] = useState<'card' | 'list'>(() => (localStorage.getItem('implViewMode') === 'list' ? 'list' : 'card'));
  const system = runtime.error ? undefined : runtime.system;
  const [fStatus, setFStatus] = useState('all');   // all|running|load_failed|pending
  const [fPush, setFPush] = useState('all');        // all|on|off
  const [fQ, setFQ] = useState('');
  const [sel, setSel] = useState<Record<string, boolean>>({});
  const [logsFor, setLogsFor] = useState<string | null>(null);   // 研发模式日志弹窗

  useEffect(() => { localStorage.setItem('implViewMode', viewMode); }, [viewMode]);
  const sync = useMemo(() => ({
    active: false, pending: false, queued: false, revisions: new Map<string, string>(),
  }), [settings.baseUrl, settings.token]);

  const loadTpls = async (): Promise<{ name: string; version: string; description: string }[] | null> => {
    const r = await api.templates(settings).catch(() => null);
    if (!sync.active) return null;
    if (!r?.ok) { setErr('模板列表加载失败，请检查服务连接'); return null; }
    const t = Array.isArray(r.json?.templates) ? r.json.templates : [];
    setTpls(t); return t;
  };
  useEffect(() => { loadTpls(); /* eslint-disable-next-line */ }, [settings.baseUrl, settings.token]);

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
          const fields = { doc, baseDoc: clone(doc), ...derive(doc), loading: false };
          if (info.config_revision) sync.revisions.set(info.id, info.config_revision);
          setInsts(prev => prev.map(p => p.id === info.id ? { ...p, ...fields } : p));
        } else {
          sync.revisions.delete(info.id);
          setInsts(prev => prev.map(p => p.id === info.id ? { ...p, loading: false } : p));
        }
      });
      await Promise.all([recent, configs]);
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
    const timer = window.setInterval(() => applyList(false), 6000);
    return () => { sync.active = false; window.clearInterval(timer); };
  }, [sync]);

  const setB = (id: string, v: string) => setBusy((b) => ({ ...b, [id]: v }));

  const runOperation = async (id: string, kind: string, action: () => Promise<void>) => {
    setB(id, kind);
    setOperationError('');
    try {
      await action();
    } catch (e: any) {
      setOperationError(`${id} · ${e.message}`);
    } finally {
      setB(id, '');
      void applyList(true);
    }
  };
  const doStart = (id: string) => runOperation(id, 'start', () => startPipeline(settings, id));
  const doStop = (id: string) => runOperation(id, 'stop', () => stopPipeline(settings, id));
  const doDel = (id: string) => {
    if (!window.confirm(`删除 ${id}？`)) return;
    return runOperation(id, 'del', async () => {
      const r = await api.del(settings, id);
      if (!r.ok) throw new Error(r.json?.error || `删除失败 (HTTP ${r.status})`);
    });
  };
  const doBuild = async (i: Inst, start = true) => {
    const doc = i.doc;
    if (!doc) return;
    await runOperation(i.id, 'build', async () => {
      await buildPipeline(settings, doc, true);
      if (start) await startPipeline(settings, i.id);
    });
  };

  const openEdit = (i: Inst) => {
    setOperationError('');
    const doc = i.doc || { id: i.id, graph: { nodes: [], edges: [] } };
    const ov = detectOverrides(doc);
    const allRuleTypes = ov.alerts?.types || i.rules.map((r) => r.type);
    setEdit({ mode: 'edit', draft: clone(doc), origId: i.id, ov, name: i.id, url: i.sourceUrl, push: i.push, rules: clone(i.rules), allRuleTypes });
  };
  const startNewFromTemplate = (tpl: TemplateDef) => {
    setOperationError('');
    const doc = tpl.doc; const dv = derive(doc); const ov = tpl.overrides || {};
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
    const caps = collectModelCapabilities(edit.draft.graph.nodes);
    const blocked = edit.rules
      .map((r) => ({ type: r.type, reason: ruleUnavailableReason(r.type, caps) }))
      .filter((x) => !!x.reason);
    if (blocked.length) {
      setErr('存在未绑定模型的告警项，不能保存：' +
        blocked.map((x) => `${ruleLabel(x.type)}（${x.reason}）`).join('；'));
      return;
    }
    const finalUrl = edit.url.trim();
    if (edit.ov.source_url && !finalUrl) {
      setErr('拉流地址不能为空');
      return;
    }
    let doc = applyOverrides(edit.draft, edit.ov, { ...edit, url: finalUrl });
    if (edit.mode === 'new') {
      doc = reId(doc, edit.name.trim(), edit.origId);
    } else {
      // 已有多路实例可能是旧版本创建的，共用同一 stream key；
      // 重新保存时按当前实例名修正，保存一次即可迁移。
      doc = ensureInstanceSinkUrls(doc, edit.name.trim());
    }
    const replace = edit.mode === 'edit';
    await runOperation(doc.id, 'build', async () => {
      await buildPipeline(settings, doc, replace);
      // 构建成功后按已有实例重试。等待期间若用户切换或修改了表单，保留新内容。
      const built: EditState = { ...edit, mode: 'edit', origId: doc.id, draft: doc };
      setEdit((current) => current === edit ? built : current);
      await startPipeline(settings, doc.id);
      setEdit((current) => current === built ? null : current);
    });
  };

  const toggleRule = (type: string) => {
    if (!edit) return;
    const on = !!edit.rules.find((r) => r.type === type);
    if (!on) {
      const reason = ruleUnavailableReason(type, collectModelCapabilities(edit.draft.graph.nodes));
      if (reason) {
        setErr(`不能开启「${ruleLabel(type)}」：${reason}`);
        return;
      }
    }
    setEdit((e) => {
      if (!e) return e;
      if (e.rules.find((r) => r.type === type)) return { ...e, rules: e.rules.filter((r) => r.type !== type) };
      const orig = derive(e.draft).rules.find((r) => r.type === type);
      return { ...e, rules: [...e.rules, orig ? clone(orig) : { type, params: { name: type } }] };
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


  const shown = insts.filter((i) => {
    if (fStatus === 'running' && i.info.state !== 'running') return false;
    if (fStatus === 'load_failed' && i.info.state !== 'load_failed') return false;
    if (fStatus === 'pending' && (i.info.state === 'running' || i.info.state === 'load_failed')) return false;
    if (fPush === 'on' && !i.push) return false;
    if (fPush === 'off' && i.push) return false;
    if (fQ) { const q = fQ.toLowerCase(); if (!(i.id.toLowerCase().includes(q) || (i.sourceUrl || '').toLowerCase().includes(q))) return false; }
    return true;
  });
  const selIds = Object.keys(sel).filter((k) => sel[k]);
  const allSel = shown.length > 0 && shown.every((i) => sel[i.id]);
  const bulk = async (kind: 'build' | 'start' | 'stop' | 'del') => {
    for (const id of selIds) {
      const it = insts.find((x) => x.id === id); if (!it) continue;
      if (kind === 'start') await doStart(id);
      else if (kind === 'stop') await doStop(id);
      else if (kind === 'del') await doDel(id);
      else if (kind === 'build') await doBuild(it);
    }
    setSel({});
  };

  const editCaps = edit ? collectModelCapabilities(edit.draft.graph.nodes) : null;
  const editDetNodes = edit ? edit.draft.graph.nodes.filter((n) => n.type === 'detection_infer') : [];
  const allRuleTypes = edit ? Array.from(new Set(edit.allRuleTypes)) : [];
  const ruleGroups = edit
    ? ALERT_CATEGORIES
        .map((cat) => ({
          cat,
          types: allRuleTypes
            .filter((t) => RULE_META[t]?.category === cat.id)
            .sort((a, b) => a.localeCompare(b)),
        }))
        .filter((g) => g.types.length)
    : [];
  const unknownRuleTypes = allRuleTypes.filter((t) => !RULE_META[t]);
  const roleStatus = editCaps ? [
    { role: 'person_behavior_det', label: '9cls' },
    { role: 'action', label: 'action' },
    { role: 'scene_det', label: 'scene' },
    { role: 'relation', label: 'relation' },
    { role: 'boundary_det', label: 'boundary' },
  ] : [];

  const renderImplRule = (t: string) => {
    if (!edit) return null;
    const on = !!edit.rules.find((r) => r.type === t);
    const rule = edit.rules.find((r) => r.type === t);
    const tk = rule ? THRESH_KEYS.find((x) => typeof rule.params[x] === 'number') : undefined;
    const dur = rule?.params?.alert_duration_ms;
    const code = rule?.params?.alarm_code;
    const reason = editCaps ? ruleUnavailableReason(t, editCaps) : null;
    const meta = RULE_META[t];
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
    <div className="impl">
      <div className="impl-top">
        <span className="impl-brand">监控实施台</span>
        <span className="impl-role">{role === 'dev' ? '研发模式' : role === 'impl' ? '实施模式' : role === 'anon' ? '未授权' : '连接中…'}</span>
        <div className="spacer" />
        <span className="impl-sub">自动同步 6s</span>
        <div className="seg">
          <button className={viewMode === 'card' ? 'on' : ''} onClick={() => setViewMode('card')}>▦ 卡片</button>
          <button className={viewMode === 'list' ? 'on' : ''} onClick={() => setViewMode('list')}>☰ 列表</button>
        </div>
        <button className="btn sm" onClick={() => onOpenAlerts()}>🔔 告警记录</button>
        <button className="btn sm" onClick={() => applyList(true)}>🔄 服务器同步</button>
        <button className="btn sm" onClick={openNew}>＋ 新增一路</button>
        <button className="btn sm ghost" onClick={() => setSettings({ ...settings, token: '' })} title="退出登录">退出</button>
        {role === 'dev' && <button className="btn sm" onClick={onBackToDev} title="当前为研发 token，可进入编辑器">模板编辑 →</button>}
      </div>
      {err && <div className="impl-err">{err}</div>}
      {!edit && operationError && <div className="impl-err">{operationError}</div>}
      <div className="impl-sum">
        共 <b>{insts.length}</b> 路 ·
        运行中 <b style={{ color: 'var(--ok)' }}>{insts.filter((i) => i.info.state === 'running').length}</b> ·
        异常 <b style={{ color: 'var(--err)' }}>{insts.filter((i) => i.info.state === 'load_failed').length}</b> ·
        待部署 <b style={{ color: 'var(--muted)' }}>{insts.filter((i) => i.info.state !== 'running' && i.info.state !== 'load_failed').length}</b>
        · API <b style={{ color: system ? 'var(--ok)' : 'var(--err)' }}>{system ? '正常' : '异常'}</b>
        · 系统 CPU <b>{utilizationText(system?.cpu_percent)}</b>
        · GPU 利用率 <b>{utilizationText(system?.gpu_util_percent)}</b>
      </div>

      <div className="impl-filter">
        <select value={fStatus} onChange={(e) => setFStatus(e.target.value)}>
          <option value="all">全部状态</option><option value="running">运行中</option>
          <option value="load_failed">异常</option><option value="pending">待部署/停止</option>
        </select>
        <select value={fPush} onChange={(e) => setFPush(e.target.value)}>
          <option value="all">全部推流</option><option value="on">推流开</option><option value="off">推流关</option>
        </select>
        <input className="impl-fq" placeholder="搜索 名称/地址" value={fQ} onChange={(e) => setFQ(e.target.value)} />
        <div className="spacer" />
        <span className="impl-sub">显示 {shown.length} / {insts.length}</span>
      </div>

      {viewMode === 'card' && (
      <div className="impl-grid">
        {shown.length === 0 && <div className="impl-empty">无匹配管道。可点「＋新增一路」从模板实例化。</div>}
        {shown.map((i) => {
          const sc = i.sc || [];
          const b = busy[i.id];
          return (
            <div key={i.id} className={'impl-card' + (i.info.state === 'load_failed' ? ' st-err' : sc.some((x) => x.level === 'err') ? ' st-err' : sc.some((x) => x.level === 'warn') ? ' st-warn' : '')}>
              <div className="impl-ch">
                <input
                  className="impl-chk"
                  type="checkbox"
                  checked={!!sel[i.id]}
                  onChange={(e) => setSel((current) => ({ ...current, [i.id]: e.target.checked }))}
                  aria-label={`选择 ${i.id}`}
                />
                <div>
                  <div className="impl-name">{i.id}</div>
                  <div className="impl-tpl">child_intrusion_fighting_fusion</div>
                  {i.info.last_error && <div style={{ color: 'var(--danger-soft)', fontSize: 10, marginTop: 2 }} title={i.info.last_error}>{i.info.last_error}</div>}
                </div>
                <span className={'impl-st ' + i.info.state} title={i.info.last_error || ''}><span className="impl-dot" />{b ? b + '…' : stateText(i.info.state)}</span>
              </div>
              {i.info.state === 'running' && i.push && i.info.play_url && <CardPreview url={i.info.play_url} />}
              <div className={'impl-alert' + (i.last ? ' hot' : '')} onClick={() => onOpenAlerts(i.id)} title="查看该管道告警记录">
                {i.last ? <>🔔 最近：{i.last.type} · {relTime(i.last.ts)} · 今日 {i.last.count24h}</> : <>🔕 最近告警：无</>}
              </div>
              <div className="impl-cb">
                <div className="impl-kv"><span className="impl-k">拉流</span><span className="impl-url">{i.loading ? '载入中…' : (i.sourceUrl || '—')}</span></div>
                <div className="impl-kv"><span className="impl-k">告警</span><div className="impl-chips">
                  {i.rules.length ? i.rules.map((r) => <span key={r.type} className="impl-chip on">{ruleLabel(r.type)}</span>) : <span className="impl-chip">—</span>}
                </div></div>
                <div className="impl-kv"><span className="impl-k">推流</span><span className={'impl-sw' + (i.push ? ' on' : '')}>{i.push ? '开' : '关'}</span></div>
                {(() => {
                  const running = i.info.state === 'running';
                  const rt = runtime.pipelines[i.id];
                  const roles = rt ? Array.from(new Set(rt.ai.map((n) => n.role || 'stream'))) : [];
                  const target = rt && rt.ai.length ? Math.max(...rt.ai.map((n) => n.targetFps)) : 0;
                  const aiFps = rt?.aiFps;
                  const badge: EncoderBadge = running ? (rt?.encoder ?? 'unknown') : 'unknown';
                  const encText = badge === 'hw' ? '硬编' : badge === 'soft-fallback' ? '软编·降级' : badge === 'soft' ? '软编' : '—';
                  const encCls = badge === 'hw' ? ' cyan' : badge === 'soft-fallback' ? ' warn' : '';
                  if (!running) {
                    return <div className="impl-kv"><span className="impl-k">运行态</span><span className="impl-rt-off">未运行</span></div>;
                  }
                  return (
                    <div className="impl-kv"><span className="impl-k">运行态</span>
                      <div className="impl-runtime">
                        {roles.map((r) => <span key={r} className="impl-role" title="调度角色">{r}</span>)}
                        <span title="AI 面：实际推理 FPS（节点处理速率）；目标来自调度器，0=自动">AI {aiFps !== undefined ? aiFps.toFixed(1) : '—'} fps · {target > 0 ? `目标${target.toFixed(1)}` : '自动'}</span>
                        {rt?.stream && <span className={'impl-enc' + (rt.stream.ok ? ' cyan' : ' warn')} title={rt.stream.detail}>{rt.stream.label}</span>}
                        <span title="媒体面：rtmp_sink 输出 FPS（无 sink 节点显示 —）">{rt?.mediaFps !== undefined ? `流 ${rt.mediaFps.toFixed(1)} fps` : '流 —'}</span>
                        {rt?.mediaFps !== undefined && <span className={'impl-enc' + encCls} title="硬件编码预算状态">{encText}</span>}
                      </div>
                    </div>
                  );
                })()}
                <div className="impl-kv"><span className="impl-k">自检</span>
                  <div className="impl-dots">{i.scBusy ? <span className="impl-sub">探测中…</span> : sc.map((x, k) => <span key={k} className={'impl-m ' + x.level} title={x.label + '：' + x.detail} />)}</div>
                  <span className="impl-diag" onClick={() => setOpenDiag((o) => ({ ...o, [i.id]: !o[i.id] }))}>{openDiag[i.id] ? '详情 ▴' : '详情 ▾'}</span>
                </div>
              </div>
              {openDiag[i.id] && (
                <div className="impl-diagbox">
                  {sc.length === 0 && <div className="impl-diagitem">点「重新自检」探测该行健康度</div>}
                  {sc.map((x, k) => <div key={k} className="impl-diagitem"><span className={'impl-dot ' + x.level} /><span className="idi-label">{x.label}</span><span className="idi-val">{x.detail}</span></div>)}
                  <div className="impl-diagitem"><span className="impl-copyc" onClick={() => fetchSc(i.id)}>↻ 重新自检</span></div>
                </div>
              )}
              <div className="impl-cf">
                {i.info.state === 'running'
                  ? <button className="btn sm" onClick={() => doStop(i.id)}>停止</button>
                  : <button className="btn sm primary" onClick={() => i.doc ? doStart(i.id) : doBuild(i)}>
                      {i.info.state === 'stopped' ? 'Start' : 'Build'}
                    </button>}
                <button className="btn sm" onClick={() => openEdit(i)} disabled={!i.doc}>配置</button>
                {i.push && <button className="btn sm" onClick={() => onOpenPreview(i.id, 'preview')}>预览</button>}
                <button className="btn sm" onClick={() => onOpenPreview(i.id, 'evidence')}>证据</button>
                <button className="btn sm" onClick={() => onOpenPreview(i.id, 'metrics')}>指标</button>
                {i.info.state !== 'running' && <button className="btn sm danger" onClick={() => doDel(i.id)}>删除</button>}
                {role === 'dev' && <button className="btn sm" onClick={() => setLogsFor(i.id)}>日志</button>}
              </div>
            </div>
          );
        })}
        <div className="impl-add" onClick={openNew}><div className="impl-plus">＋</div><div>新增一路（基于现有模板）</div></div>
      </div>
      )}

      {viewMode === 'list' && (
        <div className="impl-list">
          <table className="iltbl">
            <thead><tr>
              <th className="ilc-chk"><input type="checkbox" checked={allSel} onChange={(e) => setSel(e.target.checked ? Object.fromEntries(shown.map((i) => [i.id, true])) : {})} /></th>
              <th style={{ width: 110 }}>状态</th>
              <th style={{ width: 170 }}>名称</th>
              <th style={{ width: 230 }}>拉流地址</th>
              <th>告警项</th>
              <th style={{ width: 60 }}>推流</th>
              <th style={{ width: 110 }}>自检</th>
              <th style={{ width: 160 }}>最近告警</th>
              <th className="ilc-act">操作</th>
            </tr></thead>
            <tbody>
              {shown.length === 0 && <tr><td colSpan={9} className="impl-empty">无匹配管道</td></tr>}
              {shown.map((i) => {
                const sc = i.sc || []; const b = busy[i.id];
                const bad = i.info.state === 'load_failed' || sc.some((x) => x.level === 'err');
                return (
                  <tr key={i.id} className={bad ? 'bad' : ''}>
                    <td className="ilc-chk"><input type="checkbox" checked={!!sel[i.id]} onChange={(e) => setSel((s) => ({ ...s, [i.id]: e.target.checked }))} /></td>
                    <td><span className={'impl-st ' + i.info.state} title={i.info.last_error || ''}><span className="impl-dot" />{b ? b + '…' : stateText(i.info.state)}</span></td>
                    <td>
                      <div className="impl-name">{i.id}</div>
                      {i.info.last_error && <div style={{ color: 'var(--danger-soft)', fontSize: 10, marginTop: 2 }} title={i.info.last_error}>{i.info.last_error}</div>}
                    </td>
                    <td><span className="impl-url">{i.loading ? '载入中…' : (i.sourceUrl || '—')}</span></td>
                    <td><div className="impl-chips">{i.rules.length ? i.rules.map((r) => <span key={r.type} className="impl-chip on">{ruleLabel(r.type)}</span>) : <span className="impl-chip">—</span>}</div></td>
                    <td><span className={'impl-sw' + (i.push ? ' on' : '')}>{i.push ? '开' : '关'}</span></td>
                    <td><span className="impl-dots">{sc.map((x, k) => <span key={k} className={'impl-m ' + x.level} title={x.label + '：' + x.detail} />)}</span></td>
                    <td><span className={'il-last' + (i.last ? ' hot' : '')} onClick={() => onOpenAlerts(i.id)}>{i.last ? `${i.last.type} · ${relTime(i.last.ts)} · 今日${i.last.count24h}` : '无'}</span></td>
                    <td className="ilc-act"><div className="ilacts">
                      {i.info.state === 'running'
                        ? <button className="btn sm" onClick={() => doStop(i.id)}>停止</button>
                        : <button className="btn sm primary" onClick={() => i.doc ? doStart(i.id) : doBuild(i)}>{i.info.state === 'stopped' ? 'Start' : 'Build'}</button>}
                      <button className="btn sm" onClick={() => openEdit(i)} disabled={!i.doc}>配置</button>
                      {i.push && <button className="btn sm" onClick={() => onOpenPreview(i.id, 'preview')}>预览</button>}
                      <button className="btn sm" onClick={() => onOpenPreview(i.id, 'evidence')}>证据</button>
                      <button className="btn sm" onClick={() => onOpenPreview(i.id, 'metrics')}>指标</button>
                      {i.info.state !== 'running' && <button className="btn sm danger" onClick={() => doDel(i.id)}>删除</button>}
                      {role === 'dev' && <button className="btn sm" onClick={() => setLogsFor(i.id)}>日志</button>}
                    </div></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {selIds.length > 0 && (
        <div className="ilbulk">
          <span>已选 <b>{selIds.length}</b> 项</span>
          <button className="btn sm primary" onClick={() => bulk('build')}>批量 Build</button>
          <button className="btn sm" onClick={() => bulk('start')}>批量 Start</button>
          <button className="btn sm" onClick={() => bulk('stop')}>批量 Stop</button>
          <button className="btn sm danger" onClick={() => bulk('del')}>批量删除</button>
          <div className="spacer" />
          <button className="btn sm ghost" onClick={() => setSel({})}>取消选择</button>
        </div>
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
                  <div className="impl-hint">基于模板「{edit.origId}」实例化，推流/播放地址会自动使用实例名，避免多路串流</div></div>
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
                        <EditableCombo
                          value={edit.url}
                          options={opts}
                          placeholder={tplUrl || 'rtsp://user:pass@192.168.1.101:554/stream'}
                          onChange={(url) => setEdit({ ...edit, url })}
                        />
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
                    const available = editCaps ? types.filter((t) => !ruleUnavailableReason(t, editCaps)).length : types.length;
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
            {operationError && <div className="impl-err">{operationError}</div>}
            <div className="impl-df">
              <button className="btn" onClick={() => setEdit(null)}>取消</button>
              <div className="spacer" />
              <button className="btn primary" onClick={saveEdit} disabled={!edit.name.trim() || !!busy[edit.name.trim()]}>保存并重建</button>
            </div>
          </div>
        </>
      )}
      {logsFor && <LogViewer settings={settings} pipeline={logsFor} onClose={() => setLogsFor(null)} />}
    </div>
  );
}

function stateText(s: string) {
  return s === 'running' ? '运行中' : s === 'load_failed' ? '异常' : s === 'stopped' ? '已停止' : s === 'loading' ? '载入中' : '待部署';
}
