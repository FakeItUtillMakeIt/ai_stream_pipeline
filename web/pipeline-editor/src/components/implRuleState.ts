import { PipelineDoc, getPath } from '../types';
import {
  ITEM_ACTION_RECOGNITION, ModelCapabilities, RULE_META, canonicalRuleType,
  defaultActionMode, ruleUnavailableReason,
} from '../schema/alertCatalog';

export interface ImplRuleConfig {
  type: string;
  params: Record<string, unknown>;
}

export interface ImplRuleEditState {
  draft: PipelineDoc;
  rules: ImplRuleConfig[];
}

const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value));

function newImplRule(type: string): ImplRuleConfig {
  const params: Record<string, unknown> = { name: type };
  if (RULE_META[canonicalRuleType(type)]?.category === ITEM_ACTION_RECOGNITION)
    params.action_recongnition_mode = defaultActionMode();
  return { type, params };
}

function draftRules(doc: PipelineDoc): ImplRuleConfig[] {
  const alert = doc.graph.nodes.find((node) => node.type === 'alert');
  const rules = (getPath(alert?.params || {}, 'rules') as ImplRuleConfig[] | undefined) || [];
  return rules.map((rule) => ({ type: String(rule.type), params: rule.params || {} }));
}

export function candidateImplRule(edit: ImplRuleEditState, type: string): ImplRuleConfig {
  const active = edit.rules.find((rule) => rule.type === type);
  if (active) return clone(active);
  const original = draftRules(edit.draft).find((rule) => rule.type === type);
  return original ? clone(original) : newImplRule(type);
}

export function implRuleDisplayState(
  edit: ImplRuleEditState,
  type: string,
  caps: ModelCapabilities | null,
) {
  const active = edit.rules.find((rule) => rule.type === type);
  const rule = active || candidateImplRule(edit, type);
  return {
    on: !!active,
    rule,
    reason: caps ? ruleUnavailableReason(type, caps, rule.params) : null,
  };
}
