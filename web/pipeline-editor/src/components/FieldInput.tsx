import { useEffect, useRef, useState } from 'react';
import { FieldDef } from '../schema/nodeSchema';
import { mergeStructuredValue, unionObjectKeys, inferFieldDef } from '../graph/structuredFields';
import { ApiSettings, api } from '../api/client';
import EditableCombo from './EditableCombo';

// 通用单字段渲染器：供节点属性面板与规则子表单共用。
export default function FieldInput({ path, f, value, onChange, allNodeIds, settings, role }: {
  path: string;
  f: FieldDef;
  value: unknown;
  onChange: (val: unknown) => void;
  allNodeIds?: string[];
  settings?: ApiSettings;
  role?: string;
}) {
  const label = (
    <label className="flabel">
      {f.label || path}{f.required && <span className="req">*</span>}
      {f.hint && <span className="fhint" title={f.hint}> ⓘ</span>}
    </label>
  );

  if (f.type === 'bool')
    return <div className="field">{label}<input type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} /></div>;

  if (f.type === 'enum')
    return <div className="field">{label}
      <select value={String(value ?? '')} onChange={(e) => onChange(e.target.value)}>
        {(f.values || []).map((v) => <option key={v} value={v}>{v || '(空)'}</option>)}
      </select></div>;

  if (f.type === 'number' || f.type === 'int')
    return <div className="field">{label}
      <input type="number" step={f.step || (f.type === 'int' ? 1 : 0.01)} min={f.min} max={f.max}
        value={value === undefined ? '' : String(value)}
        onChange={(e) => onChange(e.target.value === '' ? undefined : Number(e.target.value))} /></div>;

  if (f.type === 'stringList') {
    const arr: string[] = Array.isArray(value) ? value : [];
    return <div className="field">{label}
      <input type="text" value={arr.join(', ')} placeholder="逗号分隔"
        onChange={(e) => onChange(e.target.value.split(',').map((s) => s.trim()).filter(Boolean))} /></div>;
  }

  if (f.type === 'nodeRefList') {
    const arr: string[] = Array.isArray(value) ? value : [];
    return <div className="field">{label}
      <div className="chips">
        {(allNodeIds || []).map((id) => (
          <label key={id} className="chip">
            <input type="checkbox" checked={arr.includes(id)}
              onChange={(e) => onChange(e.target.checked ? [...arr, id] : arr.filter((x) => x !== id))} />{id}
          </label>
        ))}
      </div></div>;
  }

  if (f.type === 'size') {
    const v = (value && typeof value === 'object' ? value : {}) as { width?: number; height?: number };
    const set = (k: 'width' | 'height', n: number) => onChange({ ...v, [k]: n });
    return <div className="field">{label}
      <div className="size-row">
        <input type="number" min={1} value={v.width ?? 640} aria-label="宽"
          onChange={(e) => { const n = Number(e.target.value); if (Number.isFinite(n) && n > 0) set('width', n); }} />
        <span className="size-x">×</span>
        <input type="number" min={1} value={v.height ?? 640} aria-label="高"
          onChange={(e) => { const n = Number(e.target.value); if (Number.isFinite(n) && n > 0) set('height', n); }} />
      </div></div>;
  }

  if (f.type === 'vec3') {
    const arr = Array.isArray(value) ? (value as number[]) : [0, 0, 0];
    const set = (i: number, n: number) => {
      const next = [...arr]; while (next.length < 3) next.push(0);
      next[i] = n; onChange(next);
    };
    return <div className="field">{label}
      <div className="size-row">
        {[0, 1, 2].map((i) => (
          <input key={i} type="number" step={f.step || 0.001} value={arr[i] ?? 0} aria-label={`分量${i + 1}`}
            onChange={(e) => { const n = Number(e.target.value); if (Number.isFinite(n)) set(i, n); }} />
        ))}
      </div></div>;
  }

  if (f.type === 'object') {
    const obj = (value && typeof value === 'object' && !Array.isArray(value) ? value : {}) as Record<string, unknown>;
    const keys = unionObjectKeys(f.fields, obj);
    return <div className="field">{label}
      <div className="obj-sub">
        {keys.map((k) => {
          const sub = f.fields?.[k] ?? inferFieldDef(obj[k]);
          return <FieldInput key={k} path={`${path}.${k}`} f={{ ...sub, label: sub.label || k }}
            value={obj[k]} allNodeIds={allNodeIds} settings={settings} role={role}
            onChange={(nv) => onChange(mergeStructuredValue(obj, { [k]: nv }))} />;
        })}
      </div></div>;
  }

  if (f.type === 'map') {
    return <MapField label={label} f={f} value={value} onChange={onChange} />;
  }

  if (f.type === 'model') {
    return <ModelField path={path} f={f} value={value} onChange={onChange} settings={settings} role={role} />;
  }

  if (f.type === 'json') return <JsonField label={label} value={value} onChange={onChange} />;

  return <div className="field">{label}
    <input type="text" value={value === undefined ? '' : String(value)} placeholder={f.hint}
      onChange={(e) => onChange(e.target.value)} /></div>;
}

function JsonField({ label, value, onChange }: { label: React.ReactNode; value: unknown; onChange: (v: unknown) => void }) {
  const [text, setText] = useState(() => JSON.stringify(value ?? null, null, 2));
  const [err, setErr] = useState('');
  return <div className="field">{label}
    <textarea className="jsonbox" value={text} rows={5}
      onChange={(e) => { setText(e.target.value); try { onChange(JSON.parse(e.target.value || 'null')); setErr(''); } catch (x: any) { setErr(x.message); } }} />
    {err && <div className="err">JSON: {err}</div>}</div>;
}

// 模型字段：类别目录下拉（可手填兼容 .om 等异构路径）+ dev 上传。
function ModelField({ path, f, value, onChange, settings, role }: {
  path: string; f: FieldDef; value: unknown; onChange: (v: unknown) => void;
  settings?: ApiSettings; role?: string;
}) {
  const [options, setOptions] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const category = f.category || 'detect';
  const onlyJson = path.endsWith('predicate_bank');

  const refresh = () => {
    if (!settings) return;
    api.modelsList(settings, category).then((r) => {
      if (!r.ok) return;
      let files: any[] = Array.isArray(r.json?.files) ? r.json.files : [];
      if (onlyJson) files = files.filter((x) => String(x.name).endsWith('.json'));
      setOptions(files.map((x) => String(x.path)));
    }).catch(() => {});
  };
  useEffect(refresh, [settings?.baseUrl, settings?.token, category]);

  const upload = async (file: File) => {
    if (!settings) return;
    setBusy(true); setMsg('');
    try {
      const buf = await file.arrayBuffer();
      const r = await api.modelsUpload(settings, category, file.name, buf);
      if (r.ok && r.json?.path) {
        onChange(r.json.path);
        setMsg(`已上传 ${file.name}`);
        refresh();
      } else {
        setMsg(r.json?.error || `上传失败 (${r.status})`);
      }
    } catch (e: any) {
      setMsg('上传失败: ' + (e?.message || e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="field">
      <label className="flabel">
        {f.label || path}{f.required && <span className="req">*</span>}
        {f.hint && <span className="fhint" title={f.hint}> ⓘ</span>}
      </label>
      <div className="model-row">
        <EditableCombo
          value={value === undefined ? '' : String(value)}
          options={options}
          placeholder="models/...（可手填）"
          onChange={(v) => onChange(v)}
        />
        {role === 'dev' && settings && (
          <label className={'btn tiny' + (busy ? ' disabled' : '')} title="上传模型到该类别目录（engine 会做本机 TensorRT 校验）">
            {busy ? '上传中…' : '上传'}
            <input type="file" style={{ display: 'none' }} disabled={busy}
              onChange={(e) => { const file = e.target.files?.[0]; if (file) upload(file); e.target.value = ''; }} />
          </label>
        )}
      </div>
      {msg && <div className={msg.startsWith('已上传') ? 'hint' : 'err'}>{msg}</div>}
    </div>
  );
}

// map 字段：行用局部状态承载（清空键改名时行不消失），blur 才提交；
// 外部值变化（原始 JSON 应用/切节点）时按 committed 指纹重新同步。
function MapField({ label, f, value, onChange }: {
  label: React.ReactNode; f: FieldDef; value: unknown; onChange: (v: unknown) => void;
}) {
  const toRows = (v: unknown): [string, unknown][] =>
    Object.entries(v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
  const [rows, setRows] = useState<[string, unknown][]>(() => toRows(value));
  const committed = useRef(JSON.stringify(value ?? {}));

  useEffect(() => {
    const s = JSON.stringify(value ?? {});
    if (s !== committed.current) { committed.current = s; setRows(toRows(value)); }
  }, [value]);

  const commit = (next: [string, unknown][]) => {
    const obj: Record<string, unknown> = {};
    for (const [k, v] of next) if (k && !(k in obj)) obj[k] = v;  // 重名保留先出现行
    committed.current = JSON.stringify(obj);
    onChange(obj);
  };
  const setLocal = (i: number, patch: Partial<[string, unknown]>) => {
    setRows((rs) => rs.map((r, j) => (j === i ? ([patch[0] ?? r[0], patch[1] ?? r[1]] as [string, unknown]) : r)));
  };

  return <div className="field">{label}
    <div className="map-rows">
      {rows.map(([k, v], i) => (
        <div className="map-row" key={i}>
          <input type="text" value={k} placeholder="键" aria-label="键"
            onChange={(e) => setLocal(i, [e.target.value, undefined])}
            onBlur={() => commit(rows)} />
          {f.mapValue === 'question'
            ? <input type="text" value={String((v as any)?.question ?? '')} placeholder="question"
                aria-label="question"
                onChange={(e) => setLocal(i, [undefined, { ...((v as object) || {}), question: e.target.value }])}
                onBlur={() => commit(rows)} />
            : <input type="number" step={f.mapValue === 'number' ? 0.05 : 1}
                value={Number(v) || 0} aria-label="值"
                onChange={(e) => setLocal(i, [undefined, Number(e.target.value) || 0])}
                onBlur={() => commit(rows)} />}
          <button className="btn tiny danger" onClick={() => { const next = rows.filter((_, j) => j !== i); setRows(next); commit(next); }}>✕</button>
        </div>
      ))}
      <button className="btn tiny" onClick={() => {
        const next: [string, unknown][] = [...rows, [`key_${rows.length + 1}`, f.mapValue === 'question' ? { question: '' } : 0]];
        setRows(next); commit(next);
      }}>＋ 添加</button>
    </div></div>;
}
