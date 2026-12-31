// All requests stay in the browser. No production pipeline is ever stopped by this test.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || undefined });
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 0.8 });
  page.setDefaultTimeout(7500);
  const errors = [], stops = [], contexts = [];
  page.on('pageerror', e => errors.push(e.message));
  const base = 'http://127.0.0.1:5173/';
  const pipes = Array.from({ length: 8 }, (_, i) => ({
    id: 'cam0' + (i + 1), running: i < 7, config_revision: '1',
  }));
  const metrics = Object.fromEntries(pipes.map(({ id }, i) => [id, [{
    node_name: id + '-src', type: 'rtsp_source', fps: i === 1 ? 0 : 25,
    total_packets: 1500, dropped_packets: 2, latency_ms: { avg: 7, max: 12 },
    stream_state: i === 1 ? 'recovering' : 'connected', reconnect_attempts: i === 1 ? 3 : 0,
  }]]));
  let metricsDown = false;
  let storageOk = true;
  let recovery = { status: 'ready', failed: 0 };
  let failAlerts = false;
  const draftWrites = [];
  let releaseLogs;
  const delayedLogs = new Promise(resolve => { releaseLogs = resolve; });
  const counts = new Map();
  const count = path => counts.get('/api/v1/' + path) || 0;
  const waitForCount = async (path, n) => {
    for (let i = 0; i < 100 && count(path) < n; ++i) await page.waitForTimeout(30);
    assert.equal(count(path), n, path);
  };
  await page.route('**/*', async route => {
    const req = route.request();
    const url = new URL(req.url());
    const p = url.pathname;
    counts.set(p, (counts.get(p) || 0) + 1);
    if (p === '/test.mp4') return route.fulfill({ status: 404 });
    if (url.origin !== new URL(base).origin) return route.abort();
    if (p === '/' || /^\/assets\/[\w.-]+$/.test(p)) {
      return route.fulfill({ path: path.join(process.env.WEB_DIST || 'dist', p === '/' ? 'index.html' : p) });
    }
    const send = json => route.fulfill({ json });
    if (p.endsWith('/whoami')) return send({ role: req.headers().authorization ? 'dev' : 'anon', auth_enabled: true });
    if (p === '/health') return send({ status: 'healthy', recovery, alert_storage: { ok: storageOk }, checks: { mediamtx_hls: true, mediamtx_rtmp: true } });
    if (p.endsWith('/pipeline/list')) return send({ pipelines: pipes });
    if (p.endsWith('/pipeline/save-config')) {
      draftWrites.push(req.postDataJSON());
      if (draftWrites.length === 1) return send({ config_revision: '2', draft_revision: 'draft2' });
      return route.fulfill({ status: 409, json: { code: 'revision_conflict', error: '服务器草稿已变更' } });
    }
    if (p.endsWith('/pipeline/build')) return route.fulfill({
      status: 409, json: { code: 'revision_conflict', error: '部署配置已变更' },
    });
    if (p.endsWith('/pipeline/stop')) {
      stops.push(req.postDataJSON().id);
      await new Promise(resolve => setTimeout(resolve, 80));
      return send({ status: 'ok' });
    }
    if (p.endsWith('/pipeline/status')) return send({ status: 'ok', running: true });
    if (p.endsWith('/get-config')) return send({
      draft_revision: 'draft1',
      config_revision: pipes.find(pipe => pipe.id === url.searchParams.get('id'))?.config_revision,
      template_name: url.searchParams.get('id') === 'cam01' ? '外场' : '室内',
      graph: { nodes: [
      { id: 'src', type: 'rtsp_source', params: { url: 'rtsp://demo:secret@example.invalid/cam?key=secret' } },
    ], edges: [] } });
    if (p.endsWith('/metrics')) return metricsDown ? route.fulfill({ status: 503, json: {} }) : send({
      pipelines: metrics, inference: { nodes: pipes.slice(0, 7).map(({ id }, i) => ({
        node: 'infer', role: 'detect', pipeline: id, target_fps: 12, actual_fps: i === 1 ? 0 : 11.9,
        admitted_fps: 12, ingress_samples: 100, ingress_p95_ms: 19.4, failed_count: 1,
      })), batch_workers: [{ label: 'det', model_path: 'test.engine', max_batch: 8, active_clients: 7,
        recent_avg_batch: 6.5, recent_avg_infer_ms: 9.5, effective_wait_ms: 25,
        recent_avg_wait_ms: 1.2, recent_p95_wait_ms: 3.4 }] }, system: { cpu_percent: 25, gpu_util_percent: 56, process_cpu_percent: 105 },
    });
    if (p.endsWith('/alerts/recent')) return send({ cam06: { type: '人员入侵', ts: Date.now(), count24h: 3, countToday: 3 } });
    if (p.endsWith('/alerts/stats')) return send({
      total: 10, new: 4, ack: 3, dismiss: 1, resolve: 2, types: { person_intrusion: 10 },
      daily: Array.from({ length: 7 }, (_, i) => ({ date: '2026-12-2' + (3 + i), count: i % 4 })),
    });
    if (failAlerts && p.endsWith('/alerts')) return route.fulfill({ status: 503, json: { error: 'offline' } });
    if (p.endsWith('/alerts')) return send({ total: 1, items: [{
      uid: 'evt6', type: 'person_intrusion', proc: 'new', ts: Date.now(),
      pipeline: url.searchParams.get('pipeline') || 'cam06',
    }] });
    if (p.endsWith('/evidence/list')) return send({ files: [
      { dir_index: 0, kind: 'video', category: 'event', name: 'person_intrusion_20261224_103521.mp4', size: 9000 },
    ] });
    if (p.endsWith('/logs') && !url.searchParams.get('pipeline')) {
      await delayedLogs;
      return send({ lines: [{ ts: '12:02', level: 'info', msg: 'other-pipeline' }] });
    }
    if (p.endsWith('/logs')) return send({ lines: [{ ts: '12:01', level: 'info', msg: 'log-' + url.searchParams.get('pipeline') + ' rtsp://demo:secret@example.invalid/cam' }] });
    if (p === '/agent/health') return send({ enabled: true, ok: true, tool_calling: true, backend: 'ok', llm: 'configured' });
    if (p === '/agent/chat') {
      contexts.push(req.postDataJSON().context);
      return send({ session_id: 'demo', reply: '已收到' });
    }
    return send({});
  });
  const snap = async name => {
    if (process.env.TEST_SHOTS) await page.screenshot({ path: path.join(process.env.TEST_SHOTS, name + '.png') });
  };
  const button = name => page.getByRole('button', { name, exact: true }).first();
  const visit = hash => page.evaluate(h => { location.hash = h; }, hash);
  const see = selector => page.locator(selector).first().waitFor();
  const link = name => page.getByRole('link', { name, exact: true }).first();
  const ask = async () => {
    const input = page.getByLabel('给助手发送消息');
    await input.fill('检查当前设备');
    await input.press('Enter');
    await page.getByText('已收到', { exact: true }).first().waitFor();
    await button('关闭助手').click();
  };
  await page.goto(base);
  await page.getByPlaceholder('Bearer Token').fill('demo');
  await page.locator('.login-btn').click();
  await button('实施台').click();
  await see('.impl-card.state-recovery');
  await see('.impl-url');
  assert.deepEqual(await page.locator('.gnav-tabs button').allTextContents(), ['流程编辑器','实施台','监控大屏','告警中心']);
  assert(!(await page.locator('.impl').innerText()).includes('secret'));
  await snap('devices');
  await page.getByLabel('设备模板').selectOption('外场');
  assert.deepEqual(await page.locator('.impl-name').allTextContents(), ['cam01']);
  await button('cam01 更多操作').click();
  await button('复制设备').click();
  const drawer = page.locator('.impl-drawer');
  assert.equal(await drawer.locator('input[type=text]').first().inputValue(), 'cam01_copy');
  await see('.masked-address');
  assert(!(await drawer.innerText()).includes('secret'));
  await button('取消').click();
  await button('配置').click();
  await button('显示并编辑').click();
  const source = drawer.locator('.editable-combo input').first();
  await source.fill('rtsp://local.invalid/new');
  pipes[0].config_revision = '2';
  const writing = page.waitForRequest(r => r.url().endsWith('/pipeline/build'));
  await button('保存并重建').click();
  assert.equal((await writing).postDataJSON().expected_revision, '1');
  await drawer.getByText(/部署配置已变更/).waitFor();
  assert.equal(await source.inputValue(), 'rtsp://local.invalid/new');
  assert.equal(count('pipeline/start'), 0);
  await button('取消').click();
  await page.getByLabel('设备模板').selectOption('');
  await page.getByLabel('设备状态').selectOption('issues');
  assert.deepEqual(await page.locator('.impl-name').allTextContents(), ['cam02']);
  await page.getByLabel('设备状态').selectOption('all');
  await page.getByLabel('选择 cam01').check();
  await page.locator('.impl-fq').fill('cam02');
  await page.getByLabel('选择 cam02').check();
  page.once('dialog', dialog => dialog.accept());
  const stopped = page.waitForRequest(r => r.url().endsWith('/pipeline/stop'));
  await button('批量停止').click();
  await stopped;
  await page.locator('.ilbulk').waitFor({ state: 'hidden' });
  assert.deepEqual(stops, ['cam02']);
  await link('详情').click();
  await see('.device-detail .overview-strip');
  await snap('overview');
  await link('性能指标').click();
  await see('.pv-metric-group');
  await page.locator('.pv-inference').getByText('19.4 ms', { exact: true }).waitFor();
  assert.equal(await page.locator('.pv-inference').count(), 1);
  assert.deepEqual(await page.locator('.pv-metric-title strong').allTextContents(), ['cam02']);
  await snap('metrics');
  await link('运行日志').click();
  await page.getByText('log-cam02 rtsp://***@example.invalid/cam', { exact: true }).waitFor();
  const onlyThis = page.getByLabel('仅本实例');
  const globalLogs = page.waitForRequest(r => r.url().includes('/logs?pipeline=&'));
  await onlyThis.uncheck();
  await globalLogs;
  assert.equal(await page.locator('.log-msg').count(), 0);
  await onlyThis.check();
  await see('.log-msg');
  const lateResponse = page.waitForResponse(r => r.url().includes('/logs?pipeline=&'));
  releaseLogs();
  await (await lateResponse).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(await page.locator('.log-msg').allTextContents(), ['log-cam02 rtsp://***@example.invalid/cam']);
  const downloading = page.waitForEvent('download');
  await button('下载当前日志').click();
  const download = await downloading;
  const text = await readFile(await download.path(), 'utf8');
  assert(text.includes('log-cam02') && !text.includes('secret'));
  await download.delete();
  await page.locator('.device-detail nav').getByText('关联告警').click();
  await page.locator('.al-main').first().click();
  await see('.al-detail');
  await button('AI 诊断').click();
  await ask();
  assert.deepEqual(contexts[0], { view: 'impl', pipeline_id: 'cam02', alert_uid: 'evt6' });
  await page.getByLabel('关闭详情').click();
  assert.equal(await page.locator('.impl-fq').inputValue(), 'cam02');
  await page.locator('.device-detail').waitFor({state:'hidden'});
  await page.locator('.impl-fq').fill('');
  await page.locator('.impl-card').nth(7).waitFor();
  await button('列表').click();
  await see('.iltbl .device-badge.recovery');
  assert(!(await page.locator('.iltbl').innerText()).includes('secret'));
  await snap('list');
  await button('卡片').click();
  await page.setViewportSize({ width: 390, height: 844 });
  await snap('mobile');
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.setViewportSize({ width: 1366, height: 768 });
  await visit('#/preview?id=cam01&tab=status');
  await see('.device-detail .overview-strip');
  await page.getByLabel('切换管道').selectOption('cam06');
  await page.waitForURL(/impl\?id=cam06/);
  await visit('#/preview?id=cam06&tab=metrics');
  await page.locator('.pv-node-name').filter({hasText:'cam06-src'}).first().waitFor();
  await visit('#/preview?id=cam06&tab=evidence');
  await see('.ev-card-title');
  assert(page.url().includes('#/alerts?pipeline=cam06&tab=evidence'));
  await snap('evidence');
  const filtered = page.waitForRequest(r => r.url().includes('/evidence/list?') &&
    new URL(r.url()).searchParams.get('category') === 'snapshot');
  await page.getByRole('group', { name: '证据来源分类' }).getByText('快照').click();
  assert.equal(new URL((await filtered).url()).searchParams.get('offset'), '0');
  const chinese = page.waitForRequest(r => r.url().includes('/evidence/list?') &&
    new URL(r.url()).searchParams.get('q') === '人员入侵');
  await page.getByLabel('搜索证据').fill('人员入侵');
  assert.equal(new URL((await chinese).url()).searchParams.get('category'), 'snapshot');
  await link('统计分析').click();
  await page.getByText('10.0%', {exact:true}).waitFor();
  await page.getByLabel('选择管道').selectOption('');
  await see('.ranking a');
  await snap('stats');
  await page.locator('.ranking a').first().click();
  await see('.al-main');
  await snap('alerts');
  await page.locator('.al-main').first().click();
  await see('.al-detail');
  failAlerts = true;
  await page.getByLabel('筛选管道').selectOption('cam01');
  await see('.al-err');
  assert.equal(await page.locator('.al-row').count(), 0);
  assert(await button('导出当前').isDisabled());
  assert.equal(count('alerts/ack'), 0);
  failAlerts = false;
  await page.locator('.al-detail').waitFor({ state: 'hidden' });
  await page.waitForURL(/#\/alerts\?pipeline=cam01$/);
  await button('告警中心').click();
  await page.waitForURL(/#\/alerts$/);
  await page.getByLabel('筛选管道').selectOption('cam02');
  await page.waitForURL(/#\/alerts\?pipeline=cam02$/);
  await button('告警中心').click();
  await page.waitForURL(/#\/alerts$/);
  await page.waitForFunction(() => document.querySelector('[aria-label="筛选管道"]')?.value === '');
  storageOk = false;
  await page.locator('.gnav-health').getByText('告警存储异常').waitFor({timeout: 10000});
  storageOk = true;
  recovery = { status: 'degraded', failed: 15 };
  pipes[0].play_url = '/test.mp4';
  await button('监控大屏').click();
  await see('.wall-cell.recovery');
  await page.locator('.wall-batch-row').getByText('平均批量 6.50 / 8').waitFor({state:'attached'});
  assert.match(await page.locator('.wall-batch-row').textContent(), /等待均值 1.2 ms · P95 3.4 ms · 凑批上限 25 ms/);
  assert.equal(await page.locator('.wall-stat.main b').innerText(), '3');
  await page.locator('.wall-status').getByText('启动恢复失败 15 项').waitFor();
  assert.match(await page.locator('.wall-status').getAttribute('title'), /已停止.*实时连接.*Recover/);
  await snap('startup-recovery');
  recovery = { status: 'ready', failed: 0 };
  storageOk = false;
  await page.locator('.wall-status').getByText('告警存储异常').waitFor({timeout: 12000});
  storageOk = true;
  await page.locator('.wall-status').getByText('系统运行中').waitFor({timeout: 12000});
  await page.setViewportSize({ width: 1024, height: 720 });
  assert((await page.locator('.wall-grid').boundingBox()).y < 260);
  await snap('smallwall');
  await page.setViewportSize({ width: 1366, height: 768 });
  await button('8').click();
  assert.equal(await page.locator('.wall-cell').count(), 8);
  await snap('wall');
  // Use a canvas video track to exercise native playback without requiring an H.264 codec in CI.
  const firstWallCell = page.locator('.wall-cell').first();
  const player = firstWallCell.locator('video');
  await player.evaluate(async video => {
    const canvas = document.createElement('canvas');
    video.srcObject = canvas.captureStream(5);
    canvas.getContext('2d').fillRect(0, 0, 8, 8);
    await video.play();
  });
  await see('.wall-video-state.playing');
  await page.evaluate(() => {
    const badge = document.querySelector('.wall-cell .wall-video-state');
    if (!badge) throw new Error('wall status badge not found');
    window.__wallStatusSequence = [badge.textContent?.trim() || ''];
    window.__wallStatusObserver = new MutationObserver(() => {
      const next = badge.textContent?.trim() || '';
      if (window.__wallStatusSequence.at(-1) !== next) window.__wallStatusSequence.push(next);
    });
    window.__wallStatusObserver.observe(badge, {
      attributes: true, attributeFilter: ['class'], childList: true, characterData: true, subtree: true,
    });
  });
  // 短暂 waiting 在滞回窗口内恢复 playing，不应向大屏上报 connecting。
  await player.evaluate(video => video.dispatchEvent(new Event('waiting')));
  await page.waitForTimeout(250);
  assert.equal(await firstWallCell.locator('.wall-video-state').innerText(), 'LIVE');
  await player.evaluate(video => video.dispatchEvent(new Event('playing')));
  await page.waitForTimeout(1600);
  assert.deepEqual(await page.evaluate(() => window.__wallStatusSequence), ['LIVE']);
  assert.equal(await firstWallCell.locator('.wall-video-state.playing').count(), 1);
  // 持续 waiting 超过阈值后进入 connecting，恢复 playing 后立即回到 LIVE。
  await player.evaluate(video => video.dispatchEvent(new Event('waiting')));
  await page.waitForTimeout(250);
  assert.equal(await firstWallCell.locator('.wall-video-state').innerText(), 'LIVE');
  await firstWallCell.locator('.wall-video-state.connecting').waitFor({ timeout: 2500 });
  assert.equal(await firstWallCell.locator('.wall-video-state').innerText(), '连接中');
  await player.evaluate(video => video.dispatchEvent(new Event('playing')));
  await see('.wall-video-state.playing');
  assert.deepEqual(await page.evaluate(() => {
    window.__wallStatusObserver?.disconnect();
    return window.__wallStatusSequence;
  }), ['LIVE', '连接中', 'LIVE']);
  await player.evaluate(video => video.pause());
  await see('.wall-video-state.paused');
  assert.equal(await page.locator('.wall-video-state.playing').count(), 0);
  await player.evaluate(video => video.srcObject.getTracks().forEach(track => track.stop()));
  await page.locator('.wall-cell').first().dblclick();
  await see('.wall-grid.zoomed');
  await button('还原').click();
  await button('纯视频').click();
  assert(!await page.locator('.wall-left').isVisible());
  await page.mouse.move(450, 350);
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(resolve)));
  assert(await page.locator('.pointer-light').isHidden());
  await button('显示面板').click();
  await button('4').click();
  await page.locator('.wall-alarm').first().click();
  await page.locator('.wall-cell.focused').getByText('cam06', { exact: true }).waitFor();
  await button('上一页').click();
  await page.locator('.wall-cell').first().dragTo(page.locator('.wall-cell').nth(1));
  await page.locator('.wall-cell').first().getByText('cam02', {exact:true}).waitFor();
  await page.getByLabel('轮巡间隔').selectOption('5');
  await page.locator('.wall-cell').first().getByText('cam05', {exact:true}).waitFor({ timeout: 10000 });
  await page.getByLabel('轮巡间隔').selectOption('0');
  metricsDown = true;
  await see('.wall-cell.unknown');
  assert.equal(await page.getByText('LIVE', { exact: true }).and(page.locator('.wall-cell *')).count(), 0);
  await link('告警详情').click();
  await see('.al-detail');
  metricsDown = false;
  pipes[0].play_url = '';
  pipes[7].running = true;
  counts.clear();
  stops.length = 0;
  await button('实施台').click();
  await waitForCount('selfcheck', 8);
  await page.getByLabel('全选当前', { exact: false }).check();
  counts.clear();
  page.once('dialog', dialog => dialog.accept());
  await button('批量停止').click();
  await page.locator('.ilbulk').waitFor({ state: 'hidden' });
  await waitForCount('selfcheck', 8);
  assert.equal(count('pipeline/list'), 1);
  assert.equal(count('alerts/stats'), 1);
  assert.equal(count('alerts/recent'), 1);
  assert.deepEqual(stops.sort(), pipes.map(p => p.id));
  const visibility = hidden => page.evaluate(hidden => {
    if (hidden) Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    else delete document.hidden;
    document.dispatchEvent(new Event('visibilitychange'));
  }, hidden);
  await visibility(true);
  counts.clear();
  await page.waitForTimeout(2200);
  assert.equal(count('metrics'), 0);
  await visibility(false);
  await waitForCount('metrics', 1);
  await waitForCount('pipeline/list', 1);
  await button('流程编辑器').click();
  for (const name of ['构建', '启动', '停止', '删除']) {
    await page.locator('.topbar').getByRole('button', { name, exact: true }).waitFor();
  }
  const light = page.locator('.pointer-light');
  const canvas = await page.locator('.canvas').boundingBox();
  const x = Math.floor(canvas.x + canvas.width / 2);
  const y = Math.floor(canvas.y + canvas.height / 2);
  await page.mouse.move(x, y);
  await light.waitFor({ state: 'visible' });
  assert(await page.evaluate(([x, y]) => !!document.elementFromPoint(x, y)?.closest('.canvas'), [x, y]));
  const motion = await light.evaluate(async (el, [x, y]) => {
    const center = () => {
      const rect = el.getBoundingClientRect();
      return rect.x + rect.width / 2;
    };
    const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
    await nextFrame();
    window.dispatchEvent(new PointerEvent('pointermove', { pointerType: 'mouse', clientX: x + 140, clientY: y }));
    await nextFrame();
    const first = center();
    await nextFrame();
    return { first, second: center() };
  }, [x, y]);
  assert(x < motion.first && motion.first < motion.second && motion.second <= x + 140);
  await page.mouse.move(x + 15, y, { steps: 4 });
  await snap('editor-pointer');
  await light.waitFor({ state: 'hidden', timeout: 2000 });
  await page.mouse.move(x, y);
  await light.waitFor({ state: 'visible' });
  await page.mouse.down();
  await page.mouse.move(x + 12, y + 10);
  assert(await light.isHidden());
  await page.mouse.up();
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.mouse.move(x, y);
  assert(await light.isHidden());
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.locator('.topbar input.pid').hover();
  assert(await light.isHidden());
  await page.getByTitle('同步服务器（拉运行态并导入外部新建管道）').click();
  await page.locator('select.pid option[value="cam08"]').waitFor({ state: 'attached' });
  await page.locator('select.pid').selectOption('cam01');
  const save = page.locator('button').filter({ hasText: '保存到服务器' }).first();
  await save.click();
  await page.waitForFunction(() => !!JSON.parse(localStorage.getItem('editorSavedSig') || '{}').cam01);
  assert.equal(draftWrites[0].expected_revision, '2');
  assert.equal(draftWrites[0].expected_draft_revision, 'draft1');
  const dialog = page.waitForEvent('dialog', { timeout: 5000 });
  const clicked = save.click();
  const conflict = await dialog;
  assert.match(conflict.message(), /服务器草稿已变更/);
  await conflict.accept();
  await clicked;
  assert.equal(draftWrites[1].expected_draft_revision, 'draft2');
  assert.equal(await page.locator('select.pid').inputValue(), 'cam01');
  assert.deepEqual(errors, []);
  console.log('Navigation and operations passed');
} finally {
  await browser.close();
}
