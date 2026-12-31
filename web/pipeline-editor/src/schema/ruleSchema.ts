// 告警规则子 schema：每个规则类型的参数（对齐各 *_rule.cpp 的 initialize() 实际读取的键）。
// 通用：name、rule_zones（多边形数组）。其余按类型。
import { FieldDef } from './nodeSchema';

export interface RuleTypeDef {
  label: string;
  fields: Record<string, FieldDef>;
}

// 告警类型默认代码，与后端 AlertType 枚举值保持一致。
export const DEFAULT_ALARM_CODES: Record<string, number> = {
  person_intrusion: 1,
  missing_helmet: 2,
  missing_work_clothes: 3,
  phone_call: 4,
  moving_phone_call: 4,
  smoking: 5,
  fall_down: 6,
  falling: 6,
  missing_safety_belt: 7,
  human_gathering: 8,
  absence: 9,
  sleep_on_duty: 10,
  climbing: 11,
  clambing: 11,
  rising: 22,
  fighting: 12,
  unlicensed_verdor: 13,
  photographer: 14,
  fire_lane_occupancy: 15,
  discover_crystal: 16,
  discover_visible_fire: 17,
  discover_smoke: 18,
  discover_hose_cutoff: 19,
  child_near_boundary: 20,
  person_loitering: 21,
  action_recognition: 100,
};

export function defaultAlarmCode(type: string): number {
  return DEFAULT_ALARM_CODES[type] ?? 0;
}

// 所有规则都有的公共字段
const COMMON: Record<string, FieldDef> = {
  name: { type: 'string', label: '规则名', required: true },
  alarm_code: { type: 'int', label: '告警代码', min: 0, hint: '上报 report 的 alert.alarm_code；默认=告警类型编号，可按平台要求修改' },
  rule_zones: { type: 'json', label: '区域(多边形数组)', hint: '[[[x,y],[x,y],...]]；空=全域' },
  // 基类 AlertRuleBase::parseZones() 对所有规则统一解析
  alert_duration_ms: { type: 'int', label: '告警确认(ms)', min: 0, hint: '达到时长即上报，0 表示立即上报。攀爬和起身默认 500，过程跌倒默认 300，其余默认 1000' },
  max_disappear_count: { type: 'int', label: '消失容忍帧', default: 5, min: 1, max: 255, hint: '连续多少帧未命中后结束事件' },
};

function withCommon(extra: Record<string, FieldDef>): Record<string, FieldDef> {
  return { ...COMMON, ...extra };
}

export const RULE_SCHEMA: Record<string, RuleTypeDef> = {
  person_intrusion: { label: '人员入侵', fields: withCommon({}) },
  person_loitering: {
    label: '人员徘徊', fields: withCommon({
      target_class: { type: 'string', label: '目标类别', default: 'person' },
      loiter_duration_ms: { type: 'int', label: '滞留时长(ms)', default: 10000 },
      leave_grace_ms: { type: 'int', label: '离开宽限(ms)', default: 2000 },
      duration_ms: { type: 'int', label: '确认窗口(ms, 兼容键)', hint: '建议改用“告警确认(ms)”；两者同时存在时后者优先' },
    }),
  },
  child_near_boundary: {
    label: '儿童靠近边界', fields: withCommon({
      child_class: { type: 'string', label: '儿童类别', default: 'child' },
      boundary_classes: { type: 'stringList', label: '边界类别', default: ['wall', 'gate'] },
      relation_threshold: { type: 'number', label: '关系分阈值', default: 0.2, min: 0, max: 1, step: 0.05 },
      geometric_fallback: { type: 'bool', label: '几何回退', default: false },
      max_pixel_gap: { type: 'int', label: '最大像素间距', default: 60 },
      duration_ms: { type: 'int', label: '持续时长(ms, 兼容键)', hint: '建议改用“告警确认(ms)”；两者同时存在时后者优先' },
    }),
  },
  fighting: {
    label: '打架', fields: withCommon({
      action_recongnition_mode: { type: 'enum', label: '识别方式', values: ['pose', 'model'], default: 'model' },
      fight_hold_ms: { type: 'int', label: '一次保持(ms)', default: 0 },
    }),
  },
  climbing: {
    label: '攀爬', fields: withCommon({
      action_recongnition_mode: { type: 'enum', label: '识别方式', values: ['pose', 'model'], default: 'model' },
      climb_hold_ms: { type: 'int', label: '一次保持(ms)', default: 0 },
    }),
  },
  falling: {
    label: '跌倒(过程)', fields: withCommon({
      person_class: { type: 'string', label: '人员类别', default: 'person' },
      down_class: { type: 'string', label: '倒地类别', hint: '留空兼容 down 和 fall_down' },
      down_confirm_ms: { type: 'int', label: '倒地确认(ms)' },
      track_timeout_ms: { type: 'int', label: '跟踪超时(ms)' },
    }),
  },
  fall_down: { label: '跌倒(检测框)', fields: withCommon({}) },
  human_gathering: {
    label: '人员聚集', fields: withCommon({
      // 后端按“数组”读取：第 N 个元素对应 zone N；非数组会被忽略（默认 2 人）
      gathering_thresh: { type: 'json', label: '各区域人数阈值', default: [2], hint: '数组，如 [3,5]；第 N 个对应 zone N' },
    }),
  },
  fire_lane_occupancy: {
    label: '消防通道占用', fields: withCommon({
      reference_image: { type: 'path', label: '参考图' },
      similarity_threshold: { type: 'number', label: '相似度阈值', min: 0, max: 1, step: 0.05 },
      confirm_frames: { type: 'int', label: '确认帧数' },
      init_frames: { type: 'int', label: '初始帧数' },
      update_frames: { type: 'int', label: '更新帧数' },
    }),
  },
  absence: {
    label: '离岗', fields: withCommon({
      absent_duration_ms: { type: 'int', label: '离岗判定(ms)', default: 2000, hint: '每个区域视为独立岗位，留空时从稳定轨迹学习。睡眠和倒地仍算在岗' },
    }),
  },
  // 后端注册名为 sleep_on_duty（无 sleeping_on_duty）
  sleep_on_duty: {
    label: '睡岗', fields: withCommon({
      sleeping_duration_ms: { type: 'int', label: '睡岗判定(ms)', default: 2000, hint: '同一人员持续 sleeping 达到该时长后进入告警确认，空区域为全画面' },
    }),
  },
  smoking: { label: '吸烟', fields: withCommon({}) },
  phone_call: { label: '打电话', fields: withCommon({}) },
  moving_phone_call: { label: '移动中打电话', fields: withCommon({}) },
  missing_helmet: {
    label: '未戴安全帽', fields: withCommon({
      min_person_h: { type: 'int', label: '最小人体高度(px)', default: 60, min: 0, hint: '低于此高度不判定（1080p 远处抖动过滤）' },
    }),
  },
  missing_work_clothes: {
    label: '未穿工作服', fields: withCommon({
      cover_ratio: { type: 'number', label: '工作服覆盖比', default: 0.3, min: 0, max: 1, step: 0.05, hint: '工作服框与人体框重叠面积/人体框面积，低于此判为未穿' },
      min_person_h: { type: 'int', label: '最小人体高度(px)', default: 80, min: 0 },
      min_conf: { type: 'number', label: '最低置信度', default: 0, min: 0, max: 1, step: 0.05, hint: '0=沿用管线阈值' },
    }),
  },
  missing_safety_belt: {
    label: '未系安全带', fields: withCommon({
      min_person_h: { type: 'int', label: '最小人体高度(px)', default: 60, min: 0, hint: '低于此高度或头/盔不可见时按“未知”不报' },
    }),
  },
  rising: { label: '起身', fields: withCommon({}) },
  photographer: { label: '揽拍', fields: withCommon({}) },
  unlicensed_verdor: { label: '无证摊贩', fields: withCommon({}) },
  discover_crystal: { label: '发现结晶', fields: withCommon({}) },
  discover_visible_fire: { label: '发现火焰', fields: withCommon({}) },
  discover_smoke: { label: '发现烟雾', fields: withCommon({}) },
  discover_hose_cutoff: { label: '发现软管断流', fields: withCommon({}) },
};

export function ruleTypes(): string[] { return Object.keys(RULE_SCHEMA); }

// 生成一条新规则的默认 params
export function defaultRule(type: string): { type: string; params: Record<string, unknown> } {
  const def = RULE_SCHEMA[type];
  const params: Record<string, unknown> = { name: type };
  if (def) {
    for (const [k, f] of Object.entries(def.fields)) {
      if (f.default !== undefined && k !== 'name') params[k] = JSON.parse(JSON.stringify(f.default));
    }
  }
  const code = defaultAlarmCode(type);
  if (code > 0) params.alarm_code = code;
  return { type, params };
}
