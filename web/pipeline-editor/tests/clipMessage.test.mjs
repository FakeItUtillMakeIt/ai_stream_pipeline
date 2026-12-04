import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

await build({
  entryPoints: ['src/components/AlertsView.tsx'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/clipMessage.test.cjs',
  logLevel: 'silent',
  loader: { '.css': 'empty' },
});

const require = createRequire(import.meta.url);
const { clipMissingMessage } = require('/tmp/opencode/clipMessage.test.cjs');

// CWD 之外的片段目录（../ 相对路径）：alerts/file 会 403，
// 文案必须指引去证据浏览器，而不是谎称“已清理”。
assert.ok(clipMissingMessage('../../tmp/x/a.mp4').includes('证据浏览器'));
assert.ok(!clipMissingMessage('../../tmp/x/a.mp4').includes('已清理'));
// 正常相对路径的失败（retention 清理/404）：保持“已清理或不可达”
assert.ok(clipMissingMessage('evidence_event/p/a.mp4').includes('已清理'));

console.log('clipMessage tests passed');
