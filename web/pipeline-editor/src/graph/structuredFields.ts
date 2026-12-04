import type { FieldDef } from '../schema/nodeSchema';

/**
 * 结构化字段写回：edited 覆盖同名键，original 中的未知键原样保留。
 * 保证对象里 schema 未描述的键（如 evidence.ftp 的 server/port）
 * 在结构化编辑往返中不丢失。
 */
export function mergeStructuredValue(
  original: unknown,
  edited: Record<string, unknown> | null | undefined,
): Record<string, unknown> {
  const base: Record<string, unknown> =
    original && typeof original === 'object' && !Array.isArray(original)
      ? { ...(original as Record<string, unknown>) }
      : {};
  if (edited && typeof edited === 'object') {
    for (const [k, v] of Object.entries(edited)) base[k] = v;
  }
  return base;
}

/**
 * 对象字段的渲染键集 = 子 schema 键 ∪ 当前值已有键（去重，schema 序优先）。
 * 值里有而 schema 没有的键按值类型自动出输入框（可编辑而非仅透传）。
 */
export function unionObjectKeys(
  fields: Record<string, FieldDef> | undefined,
  value: unknown,
): string[] {
  const keys: string[] = [];
  const seen = new Set<string>();
  if (fields) {
    for (const k of Object.keys(fields)) {
      if (!seen.has(k)) { seen.add(k); keys.push(k); }
    }
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    for (const k of Object.keys(value as Record<string, unknown>)) {
      if (!seen.has(k)) { seen.add(k); keys.push(k); }
    }
  }
  return keys;
}

/** 无子 schema 时按值类型推断字段类型（通用对象兜底渲染用）。 */
export function inferFieldDef(v: unknown): FieldDef {
  if (typeof v === 'boolean') return { type: 'bool' };
  if (typeof v === 'number') return { type: Number.isInteger(v) ? 'int' : 'number' };
  if (Array.isArray(v)) return { type: 'json' };
  if (v && typeof v === 'object') return { type: 'object' };
  return { type: 'string' };
}
