import assert from 'node:assert/strict';
import { build } from 'esbuild';

const result = await build({
  stdin: {
    resolveDir: process.cwd(),
    loader: 'ts',
    contents: `
      export * as catalog from './src/schema/alertCatalog.ts';
      export * as ruleState from './src/components/implRuleState.ts';
      export * as ruleSchema from './src/schema/ruleSchema.ts';
    `,
  },
  bundle: true,
  write: false,
  format: 'esm',
});
const api = await import(
  'data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].text).toString('base64')
);
const { catalog, ruleSchema, ruleState } = api;

const nodes = [
  {
    id: 'det', type: 'detection_infer',
    params: { detector_config: {
      model_role: 'person_behavior_det',
      model_categories: ['ITEM_PERSON_BEHAVIOR'],
      model_class_names: ['person', 'head', 'helmet', 'work_clothes', 'phone', 'smoking', 'down', 'sleeping'],
    } },
  },
  {
    id: 'action', type: 'action_recognition_videomae',
    params: {
      model_role: 'action',
      model_categories: ['ITEM_ACTION_RECOGNITION'],
      action_labels: ['climbing', 'fighting'],
    },
  },
  { id: 'alert', type: 'alert', params: {} },
];
const edges = [
  { from: 'det', to: 'action' },
  { from: 'action', to: 'alert' },
];
const caps = catalog.collectModelCapabilities(nodes, edges);
const polygon = [[0, 0], [100, 0], [100, 100], [0, 100]];

const makeEdit = (rules, graphNodes = nodes, graphEdges = edges) => ({
  draft: {
    id: 'demo',
    graph: {
      nodes: graphNodes.map((node) => node.id === 'alert'
        ? { ...node, params: { ...node.params, rules } }
        : node),
      edges: graphEdges,
    },
  },
  rules: [],
});

const backendGatheringDefault = 2;
assert.deepEqual(
  ruleSchema.defaultRule('human_gathering').params.gathering_thresh,
  [backendGatheringDefault],
  '研发编辑器聚集规则默认阈值应与后端默认值 2 一致',
);
const implGatheringRule = ruleState.candidateImplRule(makeEdit([]), 'human_gathering');
assert.equal(
  implGatheringRule.params.gathering_thresh,
  undefined,
  '实施台新规则应沿用后端默认阈值 2',
);

const available = ruleState.implRuleDisplayState(
  makeEdit([{
    type: 'climbing',
    params: { name: 'climbing', action_recongnition_mode: 'model', rule_zones: [] },
  }]),
  'climbing',
  caps,
);
assert.equal(available.on, false);
assert.equal(available.reason, null, '关闭但模型能力完整的攀爬规则应显示可用');

const noTrackerNodes = [nodes[0], nodes[2]];
const noTrackerEdges = [{ from: 'det', to: 'alert' }];
const noTrackerCaps = catalog.collectModelCapabilities(noTrackerNodes, noTrackerEdges);
const noTracker = ruleState.implRuleDisplayState(
  makeEdit([{ type: 'absence', params: { name: 'absence', rule_zones: [] } }],
    noTrackerNodes, noTrackerEdges),
  'absence',
  noTrackerCaps,
);
assert.equal(noTracker.on, false);
assert.match(noTracker.reason || '', /需要跟踪节点或指定岗位区域/);

const modelWithZones = ruleState.implRuleDisplayState(
  makeEdit([{ type: 'climbing', params: {
      name: 'climbing',
      action_recongnition_mode: 'model',
      rule_zones: [polygon],
  } }]),
  'climbing',
  caps,
);
assert.equal(modelWithZones.on, false);
assert.deepEqual(modelWithZones.rule.params.rule_zones, [polygon]);
assert.match(modelWithZones.reason || '', /无法定位到区域/);

console.log('implRuleState tests passed');
