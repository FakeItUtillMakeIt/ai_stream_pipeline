import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';
import { readFileSync } from 'fs';
import path from 'path';

await build({
  entryPoints: ['src/schema/ruleSchema.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/ruleSchema.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { RULE_SCHEMA, defaultRule, defaultAlarmCode } = require('/tmp/opencode/ruleSchema.test.cjs');

// alarm_code 是告警规则公共字段，默认值取告警类型编号
const field = RULE_SCHEMA.person_intrusion.fields.alarm_code;
assert.ok(field, '告警规则必须提供 alarm_code 配置字段');
assert.strictEqual(field.type, 'int');
assert.match(field.label || '', /告警代码/);

assert.strictEqual(defaultAlarmCode('person_intrusion'), 1);
assert.strictEqual(defaultAlarmCode('falling'), 6);
assert.strictEqual(defaultAlarmCode('rising'), 11);
assert.strictEqual(defaultAlarmCode('sleep_on_duty'), 10);
assert.strictEqual(defaultRule('person_intrusion').params.alarm_code, 1);
assert.strictEqual(defaultRule('sleep_on_duty').params.alarm_code, 10);

// 实施台配置告警条目时必须能编辑 alarm_code
const src = readFileSync(path.join('src', 'components', 'ImplConsole.tsx'), 'utf8');
assert.match(src, /alarm_code/, '实施台必须展示 alarm_code');
assert.match(src, /setRuleParam\(t,\s*'alarm_code'/, '实施台必须支持修改 alarm_code');

console.log('alarmCode tests passed');
