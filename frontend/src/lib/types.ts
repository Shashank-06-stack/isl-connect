export type Point2 = [number, number] | [number, number, number]
export type Point = number[]

export interface OverlayLandmarks {
  pose: Point[] | null
  left_hand: Point[] | null
  right_hand: Point[] | null
}

export interface LivePrediction {
  label: string
  confidence: number
  top: { label: string; confidence: number }[]
  stable: number
  background: boolean
}

export interface Commit {
  gloss: string
  confidence: number
  source: string
  frame: number
}

export interface FrameMessage {
  type: 'frame'
  landmarks: OverlayLandmarks
  hands: { left: boolean; right: boolean }
  pose: boolean
  framing?: 'ok' | 'too_close' | 'no_body'
  state?: 'idle' | 'signing' | 'no_model'
  mode?: 'isolated' | 'ctc' | null
  live?: LivePrediction | null
  partial?: string[]
  commits?: Commit[]
  segment_ended?: boolean
  segment_frames?: number
  raw?: number[]
  aspect?: number | null
  latency_ms: number
}

export interface EngineConfig {
  mode: 'auto' | 'isolated' | 'ctc'
  confidence_threshold: number
  window_frames: number
  end_idle_frames: number
  stable_predictions: number
  smooth_window: number
  spelling: boolean
  [k: string]: unknown
}

export interface GlossToken {
  gloss: string
  kind: 'sign' | 'fingerspell' | string
  source: string
  letters: string[]
  nonmanual: string | null
}

export interface TextToGlossResult {
  input_text: string
  glosses: GlossToken[]
  provider: string
  is_fallback: boolean
  sentence_type: string
  notes: string[]
  dropped_words: string[]
}

export interface GlossToTextResult {
  glosses: string[]
  text: string
  provider: string
  is_fallback: boolean
  confidence: string
  notes: string[]
}

export interface SignAsset {
  gloss: string
  type: 'video' | 'skeletal'
  file: string
  url: string | null
  available: boolean
  verified: boolean
  description: string
  source: string
  author: string
  demo: boolean
}

export interface PlaylistItem {
  index: number
  gloss: string
  kind: string
  source: string
  nonmanual: string | null
  status: 'available' | 'missing' | 'partial'
  asset?: SignAsset | null
  letters?: { letter: string; status: 'available' | 'missing'; asset: SignAsset | null }[]
  spelled_fallback?: boolean
}

export interface SkeletalFrame {
  t?: number
  pose: Point[] | null
  left_hand: Point[] | null
  right_hand: Point[] | null
}

export interface SkeletalAnimation {
  format: 'isl-skeletal-v1'
  gloss: string
  fps: number
  frames: SkeletalFrame[]
  source?: string
  /** image height / width of the recording; y is normalised by height, so it is multiplied by this to get true proportions */
  aspect?: number
}

export interface SampleMeta {
  id: string
  label: string
  glosses: string[]
  category: string
  fps: number
  num_frames: number
  duration_s: number
  created_at: string
  signer: string
  source: string
  hand_ratio: number
}

export interface DatasetSummary {
  total: number
  categories: Record<string, { labels: Record<string, number>; count: number; own?: number }>
  dataset_dir: string
}

export interface ModelInfo {
  loaded: boolean
  exists: boolean
  checkpoint: string
  kind?: string
  labels?: string[]
  arch?: string
  trained_at?: string
  metrics?: Record<string, number | boolean>
}

export interface SystemStatus {
  backend: { ok: boolean; python: string; uptime_s: number }
  mediapipe: { available: boolean; version: string | null; error: string | null }
  models: {
    torch: string | null
    torch_error: string | null
    errors: Record<string, string>
    isolated: ModelInfo
    ctc: ModelInfo
    alphabet: ModelInfo
    any_loaded: boolean
    vocabulary: string[]
  }
  model_message: string | null
  nlp: {
    gloss_to_text: { name: string; is_fallback: boolean; ready: boolean }
    text_to_gloss: { name: string; is_fallback: boolean; ready: boolean }
    errors: Record<string, string>
  }
  signs: { counts: { total: number; available: number; verified: number; missing_files: number }; error: string | null; asset_dir: string }
  dataset: DatasetSummary
  training: { state: string; task?: string; epoch?: number; epochs?: number; error?: string | null }
}

export interface AutoFinetuneStatus {
  enabled: boolean
  interval_hours: number
  last_run: number | null
  next_run: number | null
  next_reason: string | null
  own_recordings: number
  new_since_last_run: boolean
  camera_streams: number
  last_result: { state?: string; recordings?: number; automatic?: boolean; messages?: string[]; error?: string | null; finished_at?: number } | null
}

export interface TrainingStatus {
  state: 'idle' | 'running' | 'finished' | 'failed' | 'stopped'
  task?: string
  arch?: string
  epoch?: number
  epochs?: number
  history?: Record<string, number>[]
  log?: string[]
  result?: Record<string, unknown> | null
  error?: string | null
  data?: Record<string, unknown>
  started_at?: number
  finished_at?: number
}
