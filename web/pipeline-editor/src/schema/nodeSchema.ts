// 节点类型清单：驱动左侧面板 + 右侧属性表单。
// 字段用点路径表示嵌套(params 里的层级)，复杂结构用 json 编辑器兜底。
// 这些字段是照着各节点 configure()/configureImpl() 实际读取的键整理的。

export type FieldType =
  | 'string' | 'path' | 'number' | 'int' | 'bool' | 'enum'
  | 'stringList' | 'nodeRefList' | 'json' | 'rulelist'
  | 'size' | 'vec3' | 'object' | 'map' | 'model';

export interface FieldDef {
  type: FieldType;
  label?: string;
  required?: boolean;
  default?: unknown;
  values?: string[];      // enum
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  fields?: Record<string, FieldDef>;                    // object 子 schema
  category?: 'detect' | 'pose' | 'action' | 'relation'; // model 下拉目录
  mapValue?: 'int' | 'number' | 'question';              // map 值形态
}

export interface NodeTypeDef {
  label: string;
  category: string;
  color: string;
  fields: Record<string, FieldDef>;
}

export const CATEGORIES = [
  'source', 'decode', 'preprocess', 'infer', 'fusion',
  'track', 'alert', 'evidence', 'draw', 'sink', 'gate',
] as const;

export const CATEGORY_LABEL: Record<string, string> = {
  source: '源', decode: '解码', preprocess: '预处理', infer: '推理',
  fusion: '融合', track: '跟踪', alert: '告警', evidence: '证据',
  draw: '绘制', sink: '输出', gate: 'VLM闸门',
};

export const SCHEMA: Record<string, NodeTypeDef> = {
  // ===== source =====
  rtsp_source: {
    label: 'RTSP源', category: 'source', color: '#2f6fb0',
    fields: {
      url: { type: 'string', label: 'RTSP地址', required: true, hint: 'rtsp://...' },
      skip_frames: { type: 'int', label: '抽帧间隔', default: 1, min: 1, hint: '解码后每 N 帧输出一帧，1 表示全帧输出。' },
      io_timeout_ms: { type: 'int', label: '视频超时 (ms)', default: 10000, min: 500, max: 300000, hint: '连接、探测或等待有效视频的超时。建议大于摄像头的关键帧间隔。' },
      reconnect_attempts: { type: 'int', label: '断流重试次数', default: 10, min: -1, max: 1000000, hint: '启动成功后生效。-1 持续重试，0 跳过常规重试。收到关键帧后重置次数。' },
      recovery_interval_s: { type: 'int', label: '自动恢复间隔 (秒)', default: 0, min: 0, max: 3600, hint: '0 关闭。开启后即使启动时离线或重试耗尽，也保持管道运行并定期尝试拉流。建议 30 秒。' },
    },
  },
  file_source: {
    label: '文件源', category: 'source', color: '#2f6fb0',
    fields: {
      url: { type: 'string', label: '文件地址', required: true, hint: 'file:///path/x.mp4' },
      loop: { type: 'bool', label: '循环', default: true },
      realtime: { type: 'bool', label: '实时节奏', default: true },
      skip_frames: { type: 'int', label: '跳帧', default: 1, min: 1 },
    },
  },

  // ===== decode =====
  ffmpeg_decode: {
    label: 'FFmpeg解码', category: 'decode', color: '#5a8',
    fields: {
      hw_decoder: { type: 'bool', label: '硬解码', default: true },
      output_bgr: { type: 'bool', label: '输出BGR', default: true,
        hint: 'CPU BGR；与“输出NV12”二选一。pose/VLM 等节点仍依赖 BGR' },
      output_nv12: { type: 'bool', label: '输出NV12(GPU预处理直通)', default: false,
        hint: '仅输出 NV12 时请关闭“输出BGR”。媒体与 AI 分路时，在 frame_tee 前加 media_color 复用颜色转换结果。' },
      gpu_nv12_only: { type: 'bool', label: '仅保留 GPU NV12', default: false,
        hint: '在 NVDEC 硬解码、开启输出 NV12 且关闭输出 BGR 时生效。下游需要主存 NV12 时请关闭。' },
      hw_decoder_type: { type: 'enum', label: '硬解类型', values: ['', 'h264_cuvid', 'hevc_cuvid'] },
    },
  },

  // ===== preprocess =====
  resize_normalize: {
    label: '预处理(缩放/归一)', category: 'preprocess', color: '#7a6',
    fields: {
      output_width: { type: 'int', label: '输出宽', required: true, default: 640 },
      output_height: { type: 'int', label: '输出高', required: true, default: 640 },
      keep_aspect_ratio: { type: 'bool', label: '保持比例(letterbox)', default: true },
      mean: { type: 'vec3', label: '均值[3]', hint: '如 [0.485,0.456,0.406]' },
      std: { type: 'vec3', label: '方差[3]', hint: '如 [0.229,0.224,0.225]' },
    },
  },
  ai_sampler: {
    label: 'AI采样器', category: 'preprocess', color: '#7a6',
    fields: {
      detector_node: { type: 'string', label: '检测节点 id', required: true, default: 'infer_yolov8', hint: '读取该 detection 节点的 scheduler 目标' },
      enabled: { type: 'bool', label: '启用', default: true, hint: '关闭时保留 detection 原有门控' },
      queue: { type: 'object', fields: { capacity: { type: 'int', label: '容量', min: 1 }, drop_policy: { type: 'enum', label: '丢弃策略', values: ['drop_newest', 'drop_oldest', 'block'] } }, label: 'queue', default: { capacity: 64, drop_policy: 'drop_oldest' } },
    },
  },
  media_color: {
    label: '媒体颜色准备', category: 'preprocess', color: '#7a6',
    fields: {
      ensure_cpu_bgr: { type: 'bool', label: '下载CPU BGR', default: false,
        hint: 'GPU NV12→BGR 只做一次；下游 CPU OSD/快照需要时再开' },
      queue: { type: 'object', fields: { capacity: { type: 'int', label: '容量', min: 1 }, drop_policy: { type: 'enum', label: '丢弃策略', values: ['drop_newest', 'drop_oldest', 'block'] } }, label: 'queue', default: { capacity: 8, drop_policy: 'drop_oldest' } },
    },
  },

  // ===== infer =====
  detection_infer: {
    label: '目标检测', category: 'infer', color: '#b5b',
    fields: {
      'detector_config.model_path': { type: 'model', category: 'detect', label: '模型', required: true },
      'detector_config.conf_threshold': { type: 'number', label: '置信阈值', default: 0.25, min: 0, max: 1, step: 0.05 },
      'detector_config.class_thresholds': { type: 'map', mapValue: 'number', label: '分类置信阈值', hint: '键=类别名，值=阈值(0~1)；未配置的类别用全局置信阈值' },
      'detector_config.nms_threshold': { type: 'number', label: 'NMS阈值', default: 0.4, min: 0, max: 1, step: 0.05 },
      'detector_config.input_size': { type: 'size', label: '输入尺寸', default: { width: 640, height: 640 } },
      'detector_config.batch_size': { type: 'int', label: 'batch', default: 1, min: 1 },
      'detector_config.batch_inference': {
        type: 'bool',
        label: '跨路合批推理',
        default: false,
        hint: '同模型多路共享一个引擎并按 batch 推理；默认 max_batch=8、等待 25ms',
      },
      'detector_config.model_class_names': { type: 'stringList', label: '类别名(顺序=通道)', hint: '顺序须与模型导出一致' },
      'detector_config.model_role': { type: 'string', label: '模型角色', hint: 'person_behavior_det / scene_det / boundary_det' },
      'detector_config.model_categories': { type: 'stringList', label: '支持场景类别', hint: 'ITEM_PERSON_BEHAVIOR / ITEM_SCENE_RECOGNITION / ITEM_RELATION_RECOGNITION / ITEM_ACTION_RECOGNITION' },
      'detector_config.cuda_graph': { type: 'bool', label: 'CUDA Graph', default: true },
      'detector_config.share_model': { type: 'bool', label: '共享模型池', default: false, hint: '多路同模型复用引擎节省显存；会串行推理并自动关闭 CUDA Graph' },
      'detector_config.inference': { type: 'object', label: '推理预算', fields: { enabled: { type: 'bool', label: '启用' }, role: { type: 'enum', label: '角色', values: ['stream', 'record', 'analyze'] }, min_fps: { type: 'number', label: '最低FPS', min: 0 }, max_fps: { type: 'number', label: '最高FPS(0=自动)', min: 0 }, priority: { type: 'int', label: '优先级', min: 0 } }, hint: '{"enabled":true,"role":"stream","min_fps":4,"max_fps":0,"priority":1}；role=stream/record/analyze，max_fps=0 表示多路/高负载时自动降频' },
    },
  },
  pose_infer: {
    label: '姿态估计', category: 'infer', color: '#b5b',
    fields: {
      'model_path': { type: 'model', category: 'pose', label: '模型', required: true },
      'max_persons': { type: 'int', label: '最大人数', default: 8 },
      'conf_threshold': { type: 'number', label: '置信阈值', default: 0.3 },
      model_role: { type: 'string', label: '模型角色', hint: 'pose' },
      model_categories: { type: 'stringList', label: '支持场景类别' },
    },
  },
  action_recognition_videomae: {
    label: '动作识别(VideoMAE)', category: 'infer', color: '#b5b',
    fields: {
      model_path: { type: 'model', category: 'action', label: '模型', required: true },
      model_role: { type: 'string', label: '模型角色', default: 'action' },
      model_categories: { type: 'stringList', label: '支持场景类别', default: ['ITEM_ACTION_RECOGNITION'] },
      input_width: { type: 'int', label: '输入宽', default: 224 },
      input_height: { type: 'int', label: '输入高', default: 224 },
      num_frames: { type: 'int', label: 'clip帧数', default: 16 },
      frame_interval: { type: 'int', label: '采样间隔', default: 2 },
      window_size: { type: 'int', label: '滑窗大小', default: 16 },
      stride: { type: 'int', label: '滑窗步长', default: 8 },
      confidence_threshold: { type: 'number', label: '置信阈值', default: 0.7, min: 0, max: 1, step: 0.05 },
      batch_size: { type: 'int', label: 'batch', default: 1 },
      action_labels: { type: 'stringList', label: '动作标签', hint: '顺序须与模型输出类别一致' },
      passthrough_input: { type: 'bool', label: '透传原始帧', default: true, hint: '作并行旁支时设false' },
    },
  },
  relation_recognition: {
    label: '视觉关系', category: 'infer', color: '#b5b',
    fields: {
      model_path: { type: 'model', category: 'relation', label: '关系模型', required: true },
      model_role: { type: 'string', label: '模型角色', default: 'relation' },
      model_categories: { type: 'stringList', label: '支持场景类别', default: ['ITEM_RELATION_RECOGNITION'] },
      predicate_bank: { type: 'model', category: 'relation', label: '谓词表(.json)', required: true },
      img_size: { type: 'int', label: '输入边长', default: 448 },
      max_boxes: { type: 'int', label: '最大框数', default: 32 },
      predicates: { type: 'stringList', label: '激活谓词', default: ['beside', 'in front of', 'behind', 'on'] },
      score_threshold: { type: 'number', label: '关系分阈值', default: 0.2, min: 0, max: 1, step: 0.05 },
      box_confidence: { type: 'number', label: '框置信下限', default: 0.25, min: 0, max: 1, step: 0.05 },
      max_relations: { type: 'int', label: '单帧最大关系数', default: 256 },
      boundary_classes: { type: 'stringList', label: '边界类别', default: ['wall', 'gate'] },
      backend: { type: 'enum', label: '后端', values: ['auto', 'tensorrt', 'onnxruntime', 'cpu'], default: 'auto' },
      run_every_n_frames: { type: 'int', label: '隔帧运行', default: 1, min: 1 },
    },
  },

  // ===== fusion =====
  frame_tee: {
    label: '媒体/AI分叉', category: 'fusion', color: '#c90',
    fields: {
      queue: { type: 'object', fields: { capacity: { type: 'int', label: '容量', min: 1 }, drop_policy: { type: 'enum', label: '丢弃策略', values: ['drop_newest', 'drop_oldest', 'block'] } }, label: 'queue', default: { capacity: 8, drop_policy: 'drop_oldest' } },
    },
  },
  overlay_publish: {
    label: 'Overlay发布', category: 'fusion', color: '#c90',
    fields: {
      branch_id: { type: 'string', label: '分支标识', hint: '多模型时区分 det1/det2；默认节点 id' },
    },
  },
  latest_overlay_merge: {
    label: '最新Overlay合并', category: 'fusion', color: '#c90',
    fields: {
      overlay_ttl_ms: { type: 'int', label: 'overlay TTL(ms)', default: 1500, min: 0, hint: '超过 TTL 的分支结果不再画到当前帧' },
    },
  },
  fusion: {
    label: '融合', category: 'fusion', color: '#c90',
    fields: {
      mode: { type: 'enum', label: '模式', values: ['action', 'detection_merge', 'object_level'], default: 'action' },
      detection_sources: { type: 'nodeRefList', label: '检测来源节点', hint: 'detection_merge 模式' },
      class_offsets: { type: 'map', mapValue: 'int', label: 'class_id偏移', hint: '键=检测节点id，值=偏移' },
      wait_timeout_ms: { type: 'int', label: '配对超时(ms)', default: 200 },
      cross_nms: { type: 'bool', label: '跨源NMS', default: false },
      nms_iou_threshold: { type: 'number', label: 'NMS IoU', default: 0.5, min: 0, max: 1, step: 0.05 },
      action_source: { type: 'string', label: '动作来源节点' },
      timestamp_threshold_ms: { type: 'int', label: '动作时间戳阈值(ms)', default: 500 },
      drop_non_inference: { type: 'bool', label: '丢弃非推理包', default: false },
      action_persist: { type: 'bool', label: '持续附加动作', default: false },
      action_ttl_ms: { type: 'int', label: '动作缓存有效期(ms)', default: 1000, min: 1 },
    },
  },

  // ===== track =====
  tracker: {
    label: '跟踪', category: 'track', color: '#88c',
    fields: {
      tracker_type: { type: 'enum', label: '算法', values: ['bytetrack', 'ocsort'], default: 'bytetrack' },
      sub_stream_id: { type: 'string', label: '关联源节点id' },
    },
  },

  // ===== alert =====
  alert: {
    label: '告警规则', category: 'alert', color: '#d55',
    fields: {
      process_type: { type: 'enum', label: '执行方式', values: ['parallel', 'sequence'], default: 'parallel' },
      rules: { type: 'rulelist', label: '规则列表', required: true, hint: '[{"type":"...","params":{...}}]' },
    },
  },

  // ===== evidence =====
  evidence: {
    label: '证据(录像/截图)', category: 'evidence', color: '#0a8',
    fields: {
      video: { type: 'object', label: 'video', fields: { enabled: { type: 'bool', label: '启用' }, pre_frames: { type: 'int', label: '前置帧', min: 0 }, post_frames: { type: 'int', label: '后置帧', min: 0 }, fps: { type: 'int', label: 'FPS', min: 1 }, encoder: { type: 'string', label: '编码器' }, output_dir: { type: 'path', label: '输出目录' } }, default: { enabled: true, pre_frames: 20, post_frames: 40, fps: 25, encoder: 'libx264', output_dir: './evidence/videos' } },
      snapshot: { type: 'object', label: 'snapshot', fields: { enabled: { type: 'bool', label: '启用' }, output_dir: { type: 'path', label: '输出目录' } }, default: { enabled: true, output_dir: './evidence/snapshots' } },
      rollover: { type: 'object', label: 'rollover', fields: { enabled: { type: 'bool', label: '启用' }, retention_hours: { type: 'int', label: '保留小时', min: 0 }, check_interval_min: { type: 'int', label: '检查间隔(分)', min: 1 } }, default: { enabled: true, retention_hours: 24, check_interval_min: 10 } },
      ftp: { type: 'object', label: 'ftp', fields: { enabled: { type: 'bool', label: '启用' } }, default: { enabled: false } },
    },
  },
  evidence_recorder: {
    label: '证据片段(编码包复用)', category: 'evidence', color: '#0a8',
    fields: {
      ftp: { type: 'object', label: 'FTP上传', fields: { enabled: { type: 'bool', label: '启用' }, server: { type: 'string', label: '服务器' }, port: { type: 'int', label: '端口' }, username: { type: 'string', label: '用户名' }, password: { type: 'string', label: '密码' }, remote_dir: { type: 'string', label: '远端目录' }, use_tls: { type: 'bool', label: 'TLS' }, delete_after_upload: { type: 'bool', label: '传后删除' }, max_retry: { type: 'int', label: '重试次数', min: 0 } }, default: { enabled: false } },
      snapshot: { type: 'object', label: '快照', fields: { enabled: { type: 'bool', label: '启用' }, output_dir: { type: 'path', label: '输出目录' }, quality: { type: 'int', label: 'JPEG质量', min: 1, max: 100 }, delay_frames: { type: 'int', label: '延迟帧数(等面板入流)', min: 0 } }, default: { enabled: false, output_dir: './evidence/snapshots', quality: 90 } },
      output_dir: { type: 'path', label: '父目录(下含 video/snapshots)', default: './evidence' },
      ring_seconds: { type: 'int', label: '编码包 ring 秒', default: 8, min: 1, hint: '必须覆盖 pre_seconds，配置偏小时会自动抬高' },
      pre_seconds: { type: 'number', label: 'pre-roll 秒', default: 1, min: 0, step: 0.5 },
      post_seconds: { type: 'number', label: 'post-roll 秒', default: 2, min: 0, step: 0.5 },
      max_ring_packets: { type: 'int', label: 'ring 最大包数', default: 1024, min: 16 },
      filename_prefix: { type: 'string', label: '文件名前缀(无告警名时)', default: 'event' },
      retention_hours: { type: 'int', label: '保留小时(0=不清理)', default: 24, min: 0 },
      check_interval_min: { type: 'int', label: '清理间隔(分)', default: 10, min: 1 },
      queue: { type: 'object', fields: { capacity: { type: 'int', label: '容量', min: 1 }, drop_policy: { type: 'enum', label: '丢弃策略', values: ['drop_newest', 'drop_oldest', 'block'] } }, label: 'queue', default: { capacity: 256, drop_policy: 'drop_oldest' } },
    },
  },

  // ===== draw =====
  osd_draw: {
    label: '画面绘制(OSD)', category: 'draw', color: '#69c',
    fields: {
      snapshot: { type: 'object', label: 'snapshot', fields: { enabled: { type: 'bool', label: '启用' }, interval: { type: 'int', label: '间隔帧', min: 1 }, dir: { type: 'path', label: '目录' } }, default: { enabled: false, interval: 100, dir: './draw_snapshot/' } },
      panel: { type: 'object', label: '告警面板', fields: { enabled: { type: 'bool', label: '启用' } }, default: { enabled: true } },
    },
  },

  // ===== sink =====
  rtmp_sink: {
    label: 'RTMP推流', category: 'sink', color: '#e80',
    fields: {
      output_url: { type: 'string', label: '推流地址', required: true, hint: 'rtmp://...' },
      play_url: { type: 'string', label: '播放地址(HLS)', hint: '示例 mediamtx HLS: http://<IP>:8888/live/<stream>/index.m3u8 ｜ 管道详情支持 HLS(.m3u8) 与 mp4；WHEP/WebRTC 暂未接入' },
      io_timeout_ms: { type: 'int', label: '推流超时 (ms)', default: 5000, min: 500, max: 300000, hint: '限制 RTMP 连接和单次写入的等待时间。超时后自动重连，本地录像继续接收编码帧。' },
      encoder: { type: 'enum', label: '编码器', values: ['libx264', 'h264_nvenc', 'auto'] },
      bitrate: { type: 'int', label: '码率(kbps)', default: 4000 },
      output_width: { type: 'int', label: '输出宽', default: 1280 },
      output_height: { type: 'int', label: '输出高', default: 720 },
      queue: { type: 'object', fields: { capacity: { type: 'int', label: '容量', min: 1 }, drop_policy: { type: 'enum', label: '丢弃策略', values: ['drop_newest', 'drop_oldest', 'block'] } }, label: 'queue', default: { capacity: 10, drop_policy: 'drop_oldest' } },
    },
  },
  mp4_save: {
    label: '存MP4', category: 'sink', color: '#e80',
    fields: {
      output_url: { type: 'string', label: '输出文件', required: true, hint: './output/x.mp4' },
      output_width: { type: 'int', label: '输出宽', default: 1280, hint: '须与来流一致，否则编码崩溃' },
      output_height: { type: 'int', label: '输出高', default: 720 },
      encoder: { type: 'enum', label: '编码器', values: ['libx264', 'h264_nvenc', 'auto'] },
      bitrate: { type: 'int', label: '码率(kbps)', default: 4000 },
    },
  },

  // ===== gate =====
  vlm_gate: {
    label: 'VLM告警闸门', category: 'gate', color: '#939',
    fields: {
      enabled: { type: 'bool', label: '启用', default: true },
      passthrough: { type: 'bool', label: '全局透传', default: false, hint: '不调用VLM，所有告警直接进入report；等同关闭闸门，用于灰度回退' },
      url: { type: 'string', label: 'OpenAI兼容基址', required: true, hint: 'http://ip:port/v1' },
      api_key: { type: 'string', label: 'API Key', hint: '支持 ${ENV}' },
      model: { type: 'string', label: '模型名', required: true },
      enable_thinking: { type: 'bool', label: '思考模式', default: false },
      max_tokens: { type: 'int', label: 'max_tokens', default: 512 },
      timeout_ms: { type: 'int', label: '超时(ms)', default: 3000 },
      retries: { type: 'int', label: '重试', default: 1 },
      max_side: { type: 'int', label: '送图最长边', default: 1024 },
      confidence_threshold: { type: 'number', label: '置信阈值τ', default: 0.6, min: 0, max: 1, step: 0.05 },
      cooldown_s: { type: 'int', label: '冷却(s)', default: 30 },
      unmatched_policy: { type: 'enum', label: '未匹配告警处理', values: ['auto', 'passthrough', 'hold'], default: 'auto', hint: '仅对“各告警提示词”里没有配置的告警类型生效；已配提示词的告警仍走VLM核验' },
      review_dir: { type: 'string', label: '审计目录', default: './vlm_review' },
      prompts: { type: 'map', mapValue: 'question', label: '各告警提示词', hint: '键=告警名，值=question 文本' },
    },
  },
  report: {
    label: '告警上报', category: 'gate', color: '#939',
    fields: {
      enabled: { type: 'bool', label: '启用', default: true },
      url: { type: 'string', label: 'Webhook地址', required: true },
      api_key: { type: 'string', label: 'API Key', hint: '支持 ${ENV}' },
      attach_image: { type: 'bool', label: '附带base64图', default: true },
      image_field: { type: 'string', label: '图片字段名', default: 'snapshot_base64' },
      image_max_side: { type: 'int', label: '图片下采样(0=原样)', default: 0 },
      timeout_ms: { type: 'int', label: '超时(ms)', default: 3000 },
      retries: { type: 'int', label: '快速重试次数', default: 1, min: 0, hint: '0 表示只发送一次，同时关闭延迟补发。' },
      replay: { type: 'bool', label: '失败后延迟补发', default: true, hint: '网络异常、HTTP 408、429 或 5xx 时自动补发，最长保留 24 小时。' },
      source: { type: 'string', label: '来源标识', default: 'ai_stream' },
    },
  },
};

export function nodeTypesInCategory(cat: string): string[] {
  return Object.keys(SCHEMA).filter((t) => SCHEMA[t].category === cat);
}

// 依据 schema 生成一个节点的默认 params（只含带 default 的字段）
export function defaultParams(type: string): Record<string, unknown> {
  const def = SCHEMA[type];
  const params: Record<string, unknown> = {};
  if (!def) return params;
  for (const [path, f] of Object.entries(def.fields)) {
    if (f.default !== undefined) {
      // 深拷贝默认值，避免多节点共享
      setDefault(params, path, JSON.parse(JSON.stringify(f.default)));
    }
  }
  return params;
}

function setDefault(obj: Record<string, unknown>, path: string, val: unknown) {
  const keys = path.split('.');
  let cur: any = obj;
  for (let i = 0; i < keys.length - 1; i++) {
    if (typeof cur[keys[i]] !== 'object' || cur[keys[i]] === null) cur[keys[i]] = {};
    cur = cur[keys[i]];
  }
  cur[keys[keys.length - 1]] = val;
}
