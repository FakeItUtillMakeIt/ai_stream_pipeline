import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

await build({
  entryPoints: ['src/graph/structuredFields.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/structuredFields.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { mergeStructuredValue, unionObjectKeys } = require('/tmp/opencode/structuredFields.test.cjs');

// 未知键保留（Review Focus 1）：edited 覆盖同名键，original 独有键不丢
const orig = { enabled: false, server: 'ftp.x', port: 21, username: 'u' };
const edited = { enabled: true, port: 22 };
assert.deepStrictEqual(mergeStructuredValue(orig, edited),
  { enabled: true, server: 'ftp.x', port: 22, username: 'u' });

// 非对象 original 容错
assert.deepStrictEqual(mergeStructuredValue(null, { a: 1 }), { a: 1 });
assert.deepStrictEqual(mergeStructuredValue(undefined, {}), {});
// edited 非对象容错
assert.deepStrictEqual(mergeStructuredValue({ a: 1 }, null), { a: 1 });

// 键并集：schema 序优先 + 值独有键追加（去重）
assert.deepStrictEqual(
  unionObjectKeys({ enabled: { type: 'bool' }, port: { type: 'int' } }, { port: 21, server: 'x', enabled: false }),
  ['enabled', 'port', 'server']);
// 无 schema / 非对象值
assert.deepStrictEqual(unionObjectKeys(undefined, { b: 2, a: 1 }), ['b', 'a']);
assert.deepStrictEqual(unionObjectKeys({ a: { type: 'int' } }, null), ['a']);
assert.deepStrictEqual(unionObjectKeys(undefined, null), []);

console.log('structuredFields tests passed');
