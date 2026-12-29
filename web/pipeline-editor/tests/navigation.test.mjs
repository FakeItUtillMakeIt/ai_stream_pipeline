import assert from 'node:assert/strict';
import { build } from 'esbuild';

const result = await build({
  stdin: {
    contents: "export * from './src/api/navigation'; export * from './src/api/deviceHealth';",
    resolveDir: process.cwd(),
  },
  bundle: true, write: false, format: 'esm',
});
const { parseRoute, alertsLink, detailsLink, deviceState, publicAddress } =
  await import('data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].contents).toString('base64'));

const id = '设备 A+B&#?';
for (const tab of ['overview', 'metrics', 'logs', 'alerts']) {
  const route = parseRoute(detailsLink(id, tab, true));
  assert.equal(route.id, id);
  assert.equal(route.detail, tab);
  assert.equal(route.fromEditor, true);
}
assert.equal(parseRoute(alertsLink(id, 'stats')).pipeline, id);
assert.equal(parseRoute('#/preview').selectFirst, true);
assert.equal(parseRoute('#/impl').selectFirst, false);
for (const tab of ['status', 'preview', 'metrics', 'evidence']) {
  const route = parseRoute('#/preview?id=abc&tab=' + tab);
  assert.equal(route.redirect, tab === 'evidence' ? alertsLink('abc', tab)
    : detailsLink('abc', tab === 'metrics' ? tab : 'overview'));
}
assert.equal(publicAddress('input rtsp://user:p@ss@host:8554/a?t=secret&key=foo'),
  'input rtsp://***@host:8554/a?t=***&key=***');
assert.equal(publicAddress('rtsp://host/path'), 'rtsp://host/path');
const running = { running: true };
assert.equal(deviceState({ state: 'load_failed' }), 'failed');
assert.equal(deviceState({ state: 'stopped' }), 'stopped');
assert.equal(deviceState({ running: false }), 'pending');
assert.equal(deviceState(running), 'unknown');
assert.equal(deviceState(running, { stream: { state: 'connecting' } }), 'unknown');
assert.equal(deviceState(running, { stream: { state: 'recovering' } }), 'recovery');
assert.equal(deviceState(running, { stream: { state: 'stalled', ok: false } }), 'failed');
assert.equal(deviceState(running, { stream: { state: 'connected', ok: true } }), 'normal');
console.log('navigation and device health tests passed');
