// Exercise the actual rule form with a local graph, without touching saved pipelines.
import { build } from 'esbuild';
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';

const bundle = await build({
  stdin: {
    resolveDir: process.cwd(), loader: 'tsx',
    contents: `
      import { useState } from 'react';
      import { createRoot } from 'react-dom/client';
      import RuleEditor from './src/components/RuleEditor';
      import { collectModelCapabilities } from './src/schema/alertCatalog';
      const nodes = [
        { id: 'det', type: 'detection_infer', params: { detector_config: {
          model_role: 'person_behavior_det', model_categories: ['ITEM_PERSON_BEHAVIOR'],
          model_class_names: ['person','head','helmet','uniform','phone','smoking','down','safety_belt','sleeping']
        } } },
        { id: 'track', type: 'tracker', params: {} },
        { id: 'pose', type: 'pose_infer', params: {} },
        { id: 'action', type: 'action_recognition_videomae', params: {
          model_role: 'action', model_categories: ['ITEM_ACTION_RECOGNITION'],
          action_labels: ['climbing','fighting']
        } },
        { id: 'a', type: 'alert', params: {} },
      ];
      function Form() {
        const [rules, setRules] = useState([]);
        const [mode, setMode] = useState('none');
        const poseEdges = [{from:'det',to:'track'},{from:'track',to:'pose'},{from:'pose',to:'a'}];
        const edges = mode === 'none' ? []
          : mode === 'missing' ? undefined
          : mode === 'det' ? [{from:'det',to:'a'}]
          : mode === 'pose' ? poseEdges
          : [...poseEdges,{from:'det',to:'action'},{from:'action',to:'a'}];
        return <><button id="omit-edges" onClick={() => setMode('missing')}>omit edges</button>
          <button id="det-only" onClick={() => setMode('det')}>det only</button>
          <button id="pose-only" onClick={() => setMode('pose')}>pose only</button>
          <button id="model-only" onClick={() => setMode('model')}>model only</button>
          <button id="legacy" onClick={() => setRules([
            {type:'clambing',params:{name:'clambing',action_recongnition_mode:'pose'}}
          ])}>legacy</button>
          <RuleEditor value={rules} onChange={setRules} modelCaps={collectModelCapabilities(nodes, edges)} />
          <output>{JSON.stringify(rules)}</output></>;
      }
      createRoot(document.getElementById('root')).render(<Form />);
    `,
  },
  jsx: 'automatic', bundle: true, write: false, platform: 'browser',
});
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || undefined });
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  await page.setContent('<div id="root"></div>');
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  const menu = page.locator('.rule-toolbar select');
  const disabled = (type) => menu.locator('option[value="' + type + '"]').isDisabled();
  for (const rule of ['photographer', 'unlicensed_verdor', 'falling', 'moving_phone_call', 'climbing', 'absence'])
    assert.equal(await disabled(rule), true, rule);
  await page.click('#omit-edges');
  assert.equal(await disabled('fall_down'), true, 'omitted edges must equal an empty graph');
  await page.click('#det-only');
  for (const rule of ['fall_down', 'missing_work_clothes', 'sleep_on_duty'])
    assert.equal(await disabled(rule), false, rule);
  assert.equal(await disabled('absence'), true, 'absence without tracker or zones must be rejected');
  await page.click('#pose-only');
  for (const rule of ['falling', 'moving_phone_call', 'climbing']) {
    const expected = rule === 'climbing' ? true : false;
    assert.equal(await disabled(rule), expected, rule);
  }
  await page.click('#model-only');
  assert.equal(await disabled('climbing'), false);
  await menu.selectOption('climbing');
  assert.equal(JSON.parse(await page.locator('output').textContent())[0].params.action_recongnition_mode, 'model');
  assert.equal(await page.locator('.rule-warn').count(), 0);
  await page.click('#pose-only');
  await page.waitForSelector('.rule-warn');
  await page.locator('.rule-card-head').click();
  const recognitionMode = page.locator('.rule-card .field').filter({hasText: '识别方式'}).locator('select');
  await recognitionMode.selectOption('pose');
  await page.waitForFunction(() => !document.querySelector('.rule-warn'));
  assert.equal(JSON.parse(await page.locator('output').textContent())[0].params.action_recongnition_mode, 'pose');

  await page.click('#legacy');
  assert.equal(await page.locator('.rule-card-title b').textContent(), '攀爬');
  assert.equal(await page.locator('.rule-warn').count(), 0);
  assert.equal(await menu.locator('option[value="clambing"]').count(), 0);
  console.log('Rule editor capability checks passed');
} finally {
  await browser.close();
}
