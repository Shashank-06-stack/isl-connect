import type {
  DatasetSummary, GlossToTextResult, PlaylistItem, SampleMeta, SignAsset, SkeletalAnimation,
  SystemStatus, TextToGlossResult, TrainingStatus, AutoFinetuneStatus,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, {
      ...init,
      headers: init?.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json', ...init?.headers } : init?.headers,
    })
  } catch {
    throw new ApiError(0, 'Cannot reach the backend. Is the server running on port 8000?')
  }
  if (res.status === 401 && location.port !== '5173') {
    // shared on the network and not signed in (or the access code changed): go to the sign-in page
    location.href = `/login?next=${encodeURIComponent(location.pathname)}`
  }
  if (!res.ok) {
    let msg = res.statusText
    try {
      const body = await res.json()
      msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? body)
    } catch { /* not json */ }
    throw new ApiError(res.status, msg)
  }
  return res.json() as Promise<T>
}

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body) })

export const api = {
  health: () => request<{ ok: boolean }>('/api/health'),
  status: () => request<SystemStatus>('/api/status'),
  reloadModels: () => post('/api/models/reload', {}),

  glossToText: (glosses: string[]) => post<GlossToTextResult>('/api/nlp/gloss-to-text', { glosses }),
  textToGloss: (text: string, spellMissing = false) =>
    post<{ translation: TextToGlossResult; playlist: PlaylistItem[]; missing: string[] }>('/api/nlp/text-to-gloss', { text, spell_missing: spellMissing }),

  datasetSummary: () => request<DatasetSummary>('/api/dataset/summary'),
  samples: (category?: string, label?: string) => {
    const q = new URLSearchParams()
    if (category) q.set('category', category)
    if (label) q.set('label', label)
    return request<{ total: number; samples: SampleMeta[] }>(`/api/dataset/samples?${q}`)
  },
  sample: (id: string) => request<{ meta: SampleMeta; animation: SkeletalAnimation }>(`/api/dataset/samples/${id}`),
  saveSample: (body: { label: string; category: string; fps: number; signer: string; frames: number[][]; aspect?: number | null }) =>
    post<{ sample: SampleMeta; summary: DatasetSummary; personal_samples?: number | null }>('/api/dataset/samples', body),
  deleteSample: (id: string) => request<{ summary: DatasetSummary }>(`/api/dataset/samples/${id}`, { method: 'DELETE' }),

  signs: () => request<{ signs: SignAsset[]; counts: Record<string, number>; error: string | null; asset_dir: string }>('/api/signs'),
  resolveSigns: (glosses: string[]) => post<{ playlist: PlaylistItem[] }>('/api/signs/resolve', { glosses }),
  signFromSample: (sample_id: string, gloss?: string) => post<SignAsset>('/api/signs/from-sample', { sample_id, gloss }),
  verifySign: (gloss: string, verified: boolean) => post<SignAsset>(`/api/signs/${encodeURIComponent(gloss)}/verify`, { verified }),
  uploadSign: (form: FormData) => request<SignAsset>('/api/signs/upload', { method: 'POST', body: form }),

  trainingStart: (body: { task: string; arch: string; epochs: number; categories?: string; synthetic?: number }) =>
    post<TrainingStatus>('/api/training/start', body),
  trainingStatus: () => request<TrainingStatus>('/api/training/status'),
  whoami: () => request<{ local: boolean; admin: boolean; public_url: string | null; lan_urls: string[] }>('/api/whoami'),
  trainingStop: () => post<TrainingStatus>('/api/training/stop', {}),
  autoFinetune: () => request<AutoFinetuneStatus>('/api/training/auto'),
  setAutoFinetune: (body: { enabled?: boolean; interval_hours?: number; run_now?: boolean }) =>
    post<AutoFinetuneStatus>('/api/training/auto', body),
}

const animCache = new Map<string, Promise<SkeletalAnimation>>()
export function loadSkeletal(url: string): Promise<SkeletalAnimation> {
  if (!animCache.has(url)) {
    const p = fetch(url).then(r => {
      if (!r.ok) throw new Error(`animation ${url}: ${r.status}`)
      return r.json()
    })
    p.catch(() => animCache.delete(url))
    animCache.set(url, p)
  }
  return animCache.get(url)!
}

export function wsUrl(path: string) {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${location.host}${path}`
}
