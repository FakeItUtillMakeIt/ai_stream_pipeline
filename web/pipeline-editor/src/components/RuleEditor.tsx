import { useState } from 'react';
import { RULE_SCHEMA, ruleTypes, defaultRule } from '../schema/ruleSchema';
import {
  ALERT_CATEGORIES, ITEM_ACTION_RECOGNITION, RULE_META, ModelCapabilities,
  canonicalRuleType, categoryLabel, defaultActionMode, ruleUnavailableReason, severityTone,
} from '../schema/alertCatalog';
import { getPath, setPath, deletePath } from '../types';
import FieldInput from './FieldInput';

interface RuleItem { type: string; params: Record<string, unknown>; }

export default function RuleEditor({ value, onChange, modelCaps }: {
  value: unknown;
  onChange: (rules: RuleItem[]) => void;
  allNodeIds?: string[];
  modelCaps?: ModelCapabilities;
}) {
  const rules: RuleItem[] = Array.isArray(value) ? (value as RuleItem[]) : [];
  const [raw, setRaw] = useState(false);
  const [rawText, setRawText] = useState('');
  const [rawErr, setRawErr] = useState('');
  const [open, setOpen] = useState<Record<number, boolean>>({});

  const setRules = (next: RuleItem[]) => onChange(next);
  const unavailable = (type: string, params?: Record<string, unknown>) =>
    modelCaps ? ruleUnavailableReason(type, modelCaps, params) : null;
  const newRule = (type: string) => {
    const ruleType = canonicalRuleType(type);
    const rule = defaultRule(ruleType);
    if (RULE_META[ruleType]?.category === ITEM_ACTION_RECOGNITION)
      rule.params.action_recongnition_mode = defaultActionMode(modelCaps);
    return rule;
  };

  const addRule = (type: string) => {
    const rule = newRule(type);
    const reason = unavailable(type, rule.params);
    if (reason) return;
    setRules([...rules, rule]);
  };

  const updateType = (i: number, type: string) => {
    const replacement = newRule(type);
    const reason = unavailable(type, replacement.params);
    if (reason) return;
    const next = rules.map((r, k) => (k === i ? { type, params: replacement.params } : r));
    setRules(next);
  };
  const updateField = (i: number, path: string, val: unknown) => {
    const next = rules.map((r, k) => {
      if (k !== i) return r;
      const params = JSON.parse(JSON.stringify(r.params || {}));
      if (val === undefined || val === '' || (Array.isArray(val) && val.length === 0)) deletePath(params, path);
      else setPath(params, path, val);
      return { ...r, params };
    });
    setRules(next);
  };
  const remove = (i: number) => setRules(rules.filter((_, k) => k !== i));
  const move = (i: number, dir: -1 | 1) => {
    const j = i + dir; if (j < 0 || j >= rules.length) return;
    const next = [...rules]; [next[i], next[j]] = [next[j], next[i]]; setRules(next);
  };

  const startRaw = () => { setRawText(JSON.stringify(rules, null, 2)); setRawErr(''); setRaw(true); };
  const applyRaw = () => {
    try { const parsed = JSON.parse(rawText); if (!Array.isArray(parsed)) throw new Error('必须是数组'); setRules(parsed); setRaw(false); }
    catch (e: any) { setRawErr(e.message); }
  };

  const typeOptions = (current?: string) => {
    const legacyCurrent = current && canonicalRuleType(current) !== current
      && RULE_SCHEMA[canonicalRuleType(current)] ? current : '';
    const groups = ALERT_CATEGORIES
      .map((cat) => ({
        cat,
        types: ruleTypes()
          .filter((t) => (RULE_META[t]?.category ?? '') === cat.id)
          .sort((a, b) => a.localeCompare(b)),
      }))
      .filter((g) => g.types.length);
    const unknown = ruleTypes().filter((t) => !RULE_META[t]);
    return (
      <>
        {groups.map(({ cat, types }) => (
          <optgroup key={cat.id} label={cat.label}>
            {legacyCurrent && RULE_META[canonicalRuleType(legacyCurrent)]?.category === cat.id && (
              <option value={legacyCurrent} disabled>
                {RULE_SCHEMA[canonicalRuleType(legacyCurrent)].label} ({legacyCurrent} · 旧别名)
              </option>
            )}
            {types.map((t) => {
              const reason = unavailable(t, newRule(t).params);
              return (
                <option key={t} value={t} disabled={!!reason && t !== current}>
                  {RULE_SCHEMA[t].label} ({t}){reason ? ` — ${reason}` : ''}
                </option>
              );
            })}
          </optgroup>
        ))}
        {unknown.length > 0 && (
          <optgroup label="未分类">
            {unknown.map((t) => <option key={t} value={t}>{RULE_SCHEMA[t].label} ({t})</option>)}
          </optgroup>
        )}
      </>
    );
  };

  if (raw) {
    return (
      <div className="rule-editor">
        <div className="hint">直接编辑 rules（JSON 数组）</div>
        <textarea className="jsonbox" value={rawText} rows={16} onChange={(e) => setRawText(e.target.value)} />
        {rawErr && <div className="err">{rawErr}</div>}
        <div className="row">
          <button className="btn primary" onClick={applyRaw}>应用</button>
          <button className="btn" onClick={() => setRaw(false)}>返回表单</button>
        </div>
      </div>
    );
  }

  const renderRule = (r: RuleItem, i: number) => {
    const ruleType = canonicalRuleType(r.type);
    const def = RULE_SCHEMA[ruleType];
    const meta = RULE_META[ruleType];
    const isOpen = !!open[i];
    const reason = unavailable(r.type, r.params);
    return (
      <div key={i} className={'rule-card' + (reason ? ' rule-card-unavailable' : '')}>
        <div className="rule-card-head" onClick={() => setOpen((o) => ({ ...o, [i]: !o[i] }))}>
          <span className="caret">{isOpen ? '▾' : '▸'}</span>
          <span className="rule-card-title">
            <b>{def?.label || r.type}</b>
            <code className="rule-type">{r.type}</code>
            {meta && (
              <>
                <span className="rule-cat">{categoryLabel(meta.category)}</span>
                <span className={'sev-badge ' + severityTone(meta.severity)}>{meta.severity}</span>
              </>
            )}
            <span className="rule-name">{String(r.params?.name ?? '')}</span>
            {reason && <span className="rule-warn" title={reason}>⚠ {reason}</span>}
          </span>
          <span className="rule-actions">
            <button className="btn tiny" onClick={(e) => { e.stopPropagation(); move(i, -1); }}>↑</button>
            <button className="btn tiny" onClick={(e) => { e.stopPropagation(); move(i, 1); }}>↓</button>
            <button className="btn tiny danger" title="删除规则" onClick={(e) => { e.stopPropagation(); remove(i); }}>✕</button>
          </span>
        </div>
        {isOpen && (
          <div className="rule-card-body">
            <div className="field">
              <label className="flabel">规则类型</label>
              <select value={r.type} onChange={(e) => updateType(i, e.target.value)}>
                {typeOptions(r.type)}
              </select>
              {reason && <div className="rule-warn-block">当前模板不能启用：{reason}</div>}
            </div>
            {def && Object.entries(def.fields).map(([path, f]) => (
              <FieldInput key={path} path={path} f={f}
                value={getPath(r.params || {}, path)}
                onChange={(v) => updateField(i, path, v)} />
            ))}
          </div>
        )}
      </div>
    );
  };

  const indexed = rules.map((r, i) => ({ r, i }));
  const knownGroups = ALERT_CATEGORIES
    .map((cat) => ({
      cat,
      items: indexed
        .filter(({ r }) => (RULE_META[canonicalRuleType(r.type)]?.category ?? '') === cat.id)
        .sort((a, b) => a.r.type.localeCompare(b.r.type)),
    }))
    .filter((g) => g.items.length);
  const unknownItems = indexed.filter(({ r }) => !RULE_META[canonicalRuleType(r.type)]);

  return (
    <div className="rule-editor">
      <div className="rule-toolbar">
        <select value="" onChange={(e) => { if (e.target.value) addRule(e.target.value); }}>
          <option value="">＋ 添加规则…</option>
          {typeOptions()}
        </select>
        <span className="spacer" />
        <button className="btn tiny" onClick={startRaw}>原始 JSON</button>
      </div>

      {rules.length === 0 && <div className="hint">暂无规则，从上方选择类型添加。</div>}

      {knownGroups.map(({ cat, items }) => {
        const enabled = items.filter(({ r }) => !unavailable(r.type, r.params)).length;
        return (
          <div className="rule-group" key={cat.id}>
            <div className="rule-group-head">
              <span>{cat.label}</span>
              <span className="rule-group-sub">{enabled}/{items.length} 可用</span>
            </div>
            {items.map(({ r, i }) => renderRule(r, i))}
          </div>
        );
      })}
      {unknownItems.length > 0 && (
        <div className="rule-group">
          <div className="rule-group-head"><span>未分类</span></div>
          {unknownItems.map(({ r, i }) => renderRule(r, i))}
        </div>
      )}
    </div>
  );
}
