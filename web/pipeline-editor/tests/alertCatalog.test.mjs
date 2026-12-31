import assert from 'node:assert/strict';
import { build } from 'esbuild';

const result = await build({
  entryPoints: ['src/schema/alertCatalog.ts'],
  bundle: true,
  write: false,
  format: 'esm',
});
const catalog = await import(
  'data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].text).toString('base64')
);

const nodes = [
  {
    id: 'det', type: 'detection_infer',
    params: { detector_config: {
      model_role: 'person_behavior_det',
      model_categories: ['ITEM_PERSON_BEHAVIOR'],
      model_class_names: ['person', 'head', 'helmet', 'uniform', 'phone', 'smoking', 'down', 'sleeping'],
    } },
  },
  { id: 'track', type: 'tracker', params: {} },
  { id: 'pose', type: 'pose_infer', params: {} },
  {
    id: 'action', type: 'action_recognition_videomae',
    params: {
      model_role: 'action',
      model_categories: ['ITEM_ACTION_RECOGNITION'],
      action_labels: ['climbing', 'fighting'],
    },
  },
  { id: 'alert', type: 'alert', params: { rules: [] } },
];
const poseEdges = [
  { from: 'det', to: 'track' },
  { from: 'track', to: 'pose' },
  { from: 'pose', to: 'alert' },
];
const actionEdges = [
  ...poseEdges,
  { from: 'det', to: 'action' },
  { from: 'action', to: 'alert' },
];
const detOnlyEdges = [{ from: 'det', to: 'alert' }];

const emptyEdges = catalog.collectModelCapabilities(nodes, []);
const omittedEdges = catalog.collectModelCapabilities(nodes, undefined);
assert.equal(emptyEdges.roles.size, 0);
assert.equal(omittedEdges.roles.size, 0);
assert.equal(omittedEdges.categories.size, 0);
assert.equal(catalog.collectModelCapabilities(nodes, undefined, 'alert').roles.size, 0);

const detCaps = catalog.collectModelCapabilities(nodes, detOnlyEdges);
assert.equal(detCaps.roles.has('tracker'), false);
assert.ok(catalog.ruleUnavailableReason('absence', detCaps));
assert.ok(catalog.ruleUnavailableReason('absence', detCaps, {}));
assert.equal(catalog.ruleUnavailableReason('absence', detCaps, {
  rule_zones: [[[0, 0], [100, 0], [100, 100], [0, 100]]],
}), null);

const trackedCaps = catalog.collectModelCapabilities(nodes, poseEdges);
assert.equal(trackedCaps.roles.has('tracker'), true);
assert.equal(catalog.ruleUnavailableReason('absence', trackedCaps), null);

// A pose-only graph still defaults new action rules to model mode.
assert.equal(catalog.defaultActionMode(trackedCaps), 'model');
assert.ok(catalog.ruleUnavailableReason('climbing', trackedCaps));
assert.ok(catalog.ruleUnavailableReason('climbing', trackedCaps, {
  action_recongnition_mode: 'model',
}));
assert.equal(catalog.ruleUnavailableReason('climbing', trackedCaps, {
  action_recongnition_mode: 'pose',
}), null);
assert.equal(catalog.ruleUnavailableReason('clambing', trackedCaps, {
  action_recongnition_mode: 'pose',
}), null);
assert.equal(catalog.RULE_META.clambing, undefined);

const actionCaps = catalog.collectModelCapabilities(nodes, actionEdges);
assert.equal(catalog.ruleUnavailableReason('climbing', actionCaps, {
  action_recongnition_mode: 'model',
}), null);
assert.match(
  catalog.ruleUnavailableReason('climbing', actionCaps, {
    action_recongnition_mode: 'model',
    rule_zones: [[[0, 0], [100, 0], [100, 100], [0, 100]]],
  }),
  /无法定位到区域/,
);

console.log('alertCatalog tests passed');
