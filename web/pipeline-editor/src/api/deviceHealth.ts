import type { PipelineInfo } from './client';
import type { PipelineRuntime } from '../hooks/useRuntimeStats';

// 只用于展示和搜索。原始地址继续保存在配置中，避免将掩码写回摄像头。
export function publicAddress(value: string) {
  return value.replace(/([a-z][\w+.-]*:\/\/)[^/\s]*@/gi, '$1***@')
    .replace(/([?&][^=&#\s]+)=[^&#\s]*/g, '$1=***');
}

export const states = {
  normal: '正常运行', recovery: '等待恢复', failed: '异常', stopped: '已停止',
  pending: '待部署', unknown: '状态待确认',
};

export type DeviceState = keyof typeof states;

export function deviceState(p: PipelineInfo, rt?: PipelineRuntime): DeviceState {
  if (p.state === 'load_failed' || p.state === 'failed') return 'failed';
  if (!p.running) return p.state === 'stopped' ? 'stopped' : 'pending';
  if (!rt) return 'unknown';
  if (rt.stream?.state === 'recovering' || rt.stream?.state === 'reconnecting') return 'recovery';
  if (rt.stream?.state === 'connecting') return 'unknown';
  if (rt.stream && !rt.stream.ok) return 'failed';
  return 'normal';
}
