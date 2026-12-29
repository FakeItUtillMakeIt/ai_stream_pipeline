export const resourceNames = {
  cpu: '系统 CPU', gpu: 'GPU 利用率', ram: '系统内存', vram: '显存', disk: '根分区',
};
export type ResourceKey = keyof typeof resourceNames;
export const keys = Object.keys(resourceNames) as ResourceKey[];
export type ResourceSummary = Partial<Record<ResourceKey, {
  current?: number; limit: number; since_ms?: number;
}>>;
export type Sample = { timestamp_ms: number } & Partial<Record<ResourceKey, number>>;

export function series(samples: Sample[], key: ResourceKey) {
  const valid = samples.flatMap(s => {
    const v = s[key];
    return typeof v === 'number' && v >= 0 && v <= 100 ? [v] : [];
  });
  if (!valid.length) return null;
  const start = samples[0].timestamp_ms;
  const span = Math.max(1, samples[samples.length - 1].timestamp_ms - start);
  let previous = -Infinity;
  const paths: string[] = [];
  for (const row of samples) {
    const v = row[key];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 100) {
      previous = -Infinity;
      continue;
    }
    const x = (row.timestamp_ms - start) / span * 600;
    // 断采时留空。单点用短线段显示。
    const point = x.toFixed(1) + ' ' + (100 - v);
    paths.push((row.timestamp_ms - previous > 7500 ? 'M' + point + 'h0.1' : 'L' + point));
    previous = row.timestamp_ms;
  }
  return {
    path: paths.join(' '), peak: Math.max(...valid), count: valid.length,
    avg: (valid.reduce((sum, value) => sum + value, 0) / valid.length).toFixed(1),
  };
}
