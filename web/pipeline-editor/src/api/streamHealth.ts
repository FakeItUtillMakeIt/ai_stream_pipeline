const labels = {
  failed: '连接失败', recovering: '等待恢复', reconnecting: '重连中', stalled: '无数据',
  stopped: '已停止', connecting: '连接中', connected: '已连接',
};
const priority = Object.keys(labels);

export function streamHealth(nodes: unknown) {
  if (!Array.isArray(nodes)) return undefined;
  const streams = nodes.filter(n => priority.includes(n?.stream_state));
  if (!streams.length) return undefined;
  streams.sort((a, b) => priority.indexOf(a.stream_state) - priority.indexOf(b.stream_state));
  const describe = (n: any) => {
    const side = n.type === 'rtmp_sink' ? '推流' : n.type === 'rtsp_source' ? '拉流' : '';
    return side + labels[n.stream_state as keyof typeof labels];
  };
  const detail = streams.map(n => [
    n.node_name, describe(n),
    Number.isFinite(n.last_packet_age_ms) && n.last_packet_age_ms >= 0
      ? `距上次收发 ${(n.last_packet_age_ms / 1000).toFixed(1)} 秒` : '',
    Number.isFinite(n.reconnect_attempts) ? `重连 ${n.reconnect_attempts} 次` : '',
    Number.isFinite(n.dropped_packets) ? `累计丢包 ${n.dropped_packets}` : '',
  ].filter(Boolean).join(' · ')).join('\n');
  const first = streams[0];
  const ok = first.stream_state === 'connected';
  const label = ok && streams.length > 1 ? '流已连接' : describe(first);
  return { label, detail, ok, state: first.stream_state as string };
}
