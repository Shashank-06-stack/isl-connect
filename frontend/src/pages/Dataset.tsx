import {
  Camera, Check, CircleDot, Clapperboard, Database, Eye, Loader2, RefreshCw, Save, Square, Trash2, X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import AvatarCanvas from '../components/AvatarCanvas'
import CameraView from '../components/CameraView'
import { Banner, Card, Empty, Pill } from '../components/ui'
import { useCamera } from '../hooks/useCamera'
import { useLandmarkStream } from '../hooks/useLandmarkStream'
import { api } from '../lib/api'
import { animDuration, computeFraming, frameTimes, sampleAnimation, trueProportions } from '../lib/draw'
import type { DatasetSummary, FrameMessage, OverlayLandmarks, SampleMeta, SkeletalAnimation } from '../lib/types'

type Category = 'alphabet' | 'word' | 'sentence' | 'background'
const CATS: { id: Category; label: string; hint: string }[] = [
  { id: 'alphabet', label: 'Alphabet A–Z', hint: 'One letter per sample. Hold or perform the fingerspelled letter.' },
  { id: 'word', label: 'Words / signs', hint: 'One isolated sign per sample, e.g. HELLO, THANK-YOU.' },
  { id: 'sentence', label: 'Continuous', hint: 'Several signs performed continuously. Enter the glosses in order, separated by spaces.' },
  { id: 'background', label: 'Background', hint: 'No sign: resting, scratching, adjusting. Helps the model reject non-signs.' },
]
const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('')
const SUGGESTED_WORDS = ['HELLO', 'THANK-YOU', 'YES', 'NO', 'PLEASE', 'SORRY', 'I', 'YOU', 'NAME', 'WHAT', 'HOW', 'WHERE', 'GOOD', 'HELP', 'WATER', 'EAT', 'GO', 'COME']

function rawToAnimation(frames: number[][], fps: number, gloss: string, aspect?: number | null): SkeletalAnimation {
  const pts = (arr: number[], off: number, n: number, d: number) => {
    const out: number[][] = []
    for (let i = 0; i < n; i++) out.push(arr.slice(off + i * d, off + i * d + d))
    return out
  }
  return {
    format: 'isl-skeletal-v1', gloss, fps, aspect: aspect ?? undefined,
    frames: frames.map(f => {
      const has = (a: number, b: number) => f.slice(a, b).some(v => v !== 0)
      return {
        pose: has(0, 132) ? pts(f, 0, 33, 4) : null,
        left_hand: has(132, 195) ? pts(f, 132, 21, 3) : null,
        right_hand: has(195, 258) ? pts(f, 195, 21, 3) : null,
      }
    }),
  }
}

function LandmarkPreview({ anim: rawAnim }: { anim: SkeletalAnimation }) {
  const anim = useMemo(() => trueProportions(rawAnim), [rawAnim])
  const [t, setT] = useState(0)
  const framing = useMemo(() => computeFraming(anim), [anim])
  const times = useMemo(() => frameTimes(anim), [anim])
  const dur = animDuration(anim)
  useEffect(() => {
    let raf = 0
    const start = performance.now()
    const tick = (now: number) => { setT(((now - start) / 1000) % (dur + 0.4)); raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [dur])
  return <AvatarCanvas frame={sampleAnimation(anim, times, Math.min(t, dur))} framing={framing} className="avatar-canvas preview" />
}

export default function Dataset() {
  const cam = useCamera()
  const [landmarks, setLandmarks] = useState<OverlayLandmarks | null>(null)
  const [category, setCategory] = useState<Category>('alphabet')
  const [label, setLabel] = useState('A')
  const [signer, setSigner] = useState(() => { try { return localStorage.getItem('isl.signer') ?? '' } catch { return '' } })
  const [countdownOn, setCountdownOn] = useState(true)
  const [durationMode, setDurationMode] = useState<'fixed' | 'manual'>('fixed')
  const [seconds, setSeconds] = useState(2)
  const [autoSave, setAutoSave] = useState(false)
  const [target, setTarget] = useState(30)
  const [phase, setPhase] = useState<'idle' | 'countdown' | 'recording' | 'review' | 'saving'>('idle')
  const [count, setCount] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [recorded, setRecorded] = useState<{ frames: number[][]; fps: number; handRatio: number } | null>(null)
  const [summary, setSummary] = useState<DatasetSummary | null>(null)
  const [message, setMessage] = useState<{ tone: 'success' | 'danger' | 'info'; text: string } | null>(null)
  const [browse, setBrowse] = useState<string | null>(null)
  const [samples, setSamples] = useState<SampleMeta[]>([])
  const [confirmId, setConfirmId] = useState<string | null>(null)
  const [preview, setPreview] = useState<{ id: string; anim: SkeletalAnimation } | null>(null)
  const framesRef = useRef<number[][]>([])
  const aspectRef = useRef<number | null>(null)  // camera frame height / width, stored with each sample
  const handsRef = useRef(0)
  const startRef = useRef(0)
  const phaseRef = useRef(phase)
  phaseRef.current = phase

  useEffect(() => { try { localStorage.setItem('isl.signer', signer) } catch { /* storage blocked */ } }, [signer])

  const refresh = useCallback(() => api.datasetSummary().then(setSummary).catch(e => setMessage({ tone: 'danger', text: e.message })), [])
  useEffect(() => { refresh() }, [refresh])

  const onFrame = useCallback((m: FrameMessage) => {
    setLandmarks(m.landmarks)
    if (m.aspect) aspectRef.current = m.aspect
    if (phaseRef.current === 'recording' && m.raw) {
      framesRef.current.push(m.raw)
      if (m.hands.left || m.hands.right) handsRef.current++
    }
  }, [])
  const stream = useLandmarkStream({ videoRef: cam.videoRef, active: cam.status === 'on', mode: 'collect', includeRaw: true, onFrame })

  const labelCounts = summary?.categories[category]?.labels ?? {}
  const normLabel = label.trim().toUpperCase().replace(/\s+/g, category === 'sentence' ? ' ' : '-')
  const currentCount = labelCounts[category === 'sentence' ? normLabel.split(' ').filter(Boolean).join('+') : (category === 'background' && !normLabel.startsWith('_') ? `_${normLabel}` : normLabel)] ?? 0

  const save = useCallback(async (rec: { frames: number[][]; fps: number }) => {
    setPhase('saving')
    try {
      const r = await api.saveSample({ label: normLabel, category, fps: rec.fps, signer, frames: rec.frames, aspect: aspectRef.current })
      setSummary(r.summary)
      setMessage({ tone: 'success', text: `Saved ${r.sample.label} · ${r.sample.num_frames} frames (${r.sample.duration_s}s)` +
        (r.personal_samples ? ` · usable right away in Sign to Speech (${r.personal_samples} of your recordings loaded, no training needed)` : '') })
      setRecorded(null)
      if (browse === r.sample.label) api.samples(category, browse).then(x => setSamples(x.samples))
    } catch (e) {
      setMessage({ tone: 'danger', text: (e as Error).message })
      setPhase('review')
      return
    }
    setPhase('idle')
  }, [normLabel, category, signer, browse])

  const stopRecording = useCallback(() => {
    if (phaseRef.current !== 'recording') return
    const frames = framesRef.current
    const dur = (performance.now() - startRef.current) / 1000
    const rec = { frames, fps: Math.max(1, Math.round((frames.length / Math.max(dur, 0.1)) * 10) / 10), handRatio: frames.length ? handsRef.current / frames.length : 0 }
    if (frames.length < 4) {
      setMessage({ tone: 'danger', text: 'Too few frames were captured. Check that the recognition server is connected.' })
      setPhase('idle')
      return
    }
    setRecorded(rec)
    if (autoSave && rec.handRatio >= 0.3) save(rec)
    else setPhase('review')
  }, [autoSave, save])

  const beginRecording = useCallback(() => {
    framesRef.current = []
    handsRef.current = 0
    startRef.current = performance.now()
    setPhase('recording')
  }, [])

  const start = () => {
    if (!normLabel) { setMessage({ tone: 'danger', text: 'Enter a label first.' }); return }
    if (stream.status !== 'ready') { setMessage({ tone: 'danger', text: 'Start the camera and wait for the server connection.' }); return }
    setMessage(null)
    setRecorded(null)
    if (countdownOn) { setCount(3); setPhase('countdown') } else beginRecording()
  }

  // countdown
  useEffect(() => {
    if (phase !== 'countdown') return
    if (count <= 0) { beginRecording(); return }
    const id = setTimeout(() => setCount(c => c - 1), 700)
    return () => clearTimeout(id)
  }, [phase, count, beginRecording])

  // recording timer
  useEffect(() => {
    if (phase !== 'recording') return
    const id = setInterval(() => {
      const s = (performance.now() - startRef.current) / 1000
      setElapsed(s)
      if (durationMode === 'fixed' && s >= seconds) stopRecording()
    }, 50)
    return () => clearInterval(id)
  }, [phase, durationMode, seconds, stopRecording])

  // keyboard: space to record / stop, Enter to save, Esc to discard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT' || (e.target as HTMLElement)?.tagName === 'TEXTAREA' || (e.target as HTMLElement)?.tagName === 'SELECT') return
      if (e.code === 'Space') {
        e.preventDefault()
        if (phaseRef.current === 'recording') stopRecording()
        else if (phaseRef.current === 'idle' || phaseRef.current === 'review') start()
      } else if (e.key === 'Enter' && phaseRef.current === 'review' && recorded) save(recorded)
      else if (e.key === 'Escape' && phaseRef.current === 'review') { setRecorded(null); setPhase('idle') }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const openLabel = async (l: string) => {
    setBrowse(l)
    setConfirmId(null)
    setPreview(null)
    try { setSamples((await api.samples(category, l)).samples) } catch (e) { setMessage({ tone: 'danger', text: (e as Error).message }) }
  }
  const del = async (id: string) => {
    try {
      const r = await api.deleteSample(id)
      setSummary(r.summary)
      setSamples(s => s.filter(x => x.id !== id))
      setConfirmId(null)
      if (preview?.id === id) setPreview(null)
    } catch (e) { setMessage({ tone: 'danger', text: (e as Error).message }) }
  }
  const showPreview = async (id: string) => {
    try { const r = await api.sample(id); setPreview({ id, anim: r.animation }) } catch (e) { setMessage({ tone: 'danger', text: (e as Error).message }) }
  }
  const toAnimation = async (s: SampleMeta) => {
    try {
      const a = await api.signFromSample(s.id, s.label)
      setMessage({ tone: 'success', text: `Created skeletal animation for ${a.gloss} (unverified). Mark it verified on the System page once an ISL signer has reviewed it.` })
    } catch (e) { setMessage({ tone: 'danger', text: (e as Error).message }) }
  }

  const recAnim = useMemo(() => (recorded ? rawToAnimation(recorded.frames, recorded.fps, normLabel, aspectRef.current) : null), [recorded, normLabel])
  const catInfo = CATS.find(c => c.id === category)!
  const sortedLabels = Object.entries(labelCounts).sort((a, b) => a[0].localeCompare(b[0]))

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1><Database size={26} /> Dataset collection</h1>
          <p className="muted">Record MediaPipe landmark sequences to train our own recognition models. Only landmark coordinates are stored, never video.</p>
        </div>
        <div className="row gap">
          <Pill tone="accent" dot={false}>{summary?.total ?? 0} samples</Pill>
          <button className="icon-btn" onClick={refresh} aria-label="Refresh"><RefreshCw size={17} /></button>
        </div>
      </div>

      <div className="split">
        <div className="col">
          <Card title="Recorder" icon={<Camera size={18} />}>
            <CameraView
              videoRef={cam.videoRef}
              status={cam.status}
              landmarks={landmarks}
              badge={cam.status === 'on' && <span className={`rec-state ${phase === 'recording' ? 'recording' : ''}`}>
                {phase === 'recording' ? <><CircleDot size={13} /> REC {elapsed.toFixed(1)}s · {framesRef.current.length} frames</> : stream.status === 'ready' ? `Ready · ${stream.fps} fps` : stream.status}
              </span>}
            >
              {phase === 'countdown' && <div className="countdown">{count || 'Go'}</div>}
              {phase === 'recording' && durationMode === 'fixed' && (
                <div className="rec-progress"><span style={{ width: `${Math.min(100, (elapsed / seconds) * 100)}%` }} /></div>
              )}
            </CameraView>
            {cam.error && <Banner tone="danger">{cam.error}</Banner>}

            <div className="row gap wrap mt">
              {cam.status !== 'on'
                ? <button className="btn primary" onClick={cam.start} disabled={cam.status === 'requesting'}><Camera size={16} /> Start camera</button>
                : <button className="btn danger-soft" onClick={cam.stop} disabled={phase === 'recording'}><Square size={14} /> Stop camera</button>}
              {phase === 'recording' ? (
                <button className="btn danger" onClick={stopRecording}><Square size={14} /> Stop recording</button>
              ) : (
                <button className="btn record" onClick={start} disabled={cam.status !== 'on' || phase === 'countdown' || phase === 'saving'}>
                  <CircleDot size={16} /> Record sample
                </button>
              )}
              <span className="muted small">Space = record / stop</span>
            </div>

            {phase === 'review' && recorded && recAnim && (
              <div className="review">
                <LandmarkPreview anim={recAnim} />
                <div className="review-info">
                  <h4>Review recording</h4>
                  <p><strong>{normLabel}</strong> · {recorded.frames.length} frames · {(recorded.frames.length / recorded.fps).toFixed(1)}s · {recorded.fps} fps</p>
                  <p className={recorded.handRatio < 0.5 ? 'warn-text' : 'muted'}>Hands visible in {Math.round(recorded.handRatio * 100)}% of frames
                    {recorded.handRatio < 0.5 && ': consider re-recording'}</p>
                  <div className="row gap mt-sm">
                    <button className="btn primary sm" onClick={() => save(recorded)}><Save size={15} /> Save</button>
                    <button className="btn secondary sm" onClick={() => { setRecorded(null); setPhase('idle') }}><X size={15} /> Discard</button>
                  </div>
                  <p className="muted small mt-xs">Enter = save · Esc = discard</p>
                </div>
              </div>
            )}
            {phase === 'saving' && <p className="muted mt-sm"><Loader2 size={14} className="spin" /> Saving…</p>}
            {message && <Banner tone={message.tone}>{message.text}</Banner>}
          </Card>
        </div>

        <div className="col">
          <Card title="What are you recording?">
            <div className="tabs" role="tablist">
              {CATS.map(c => (
                <button key={c.id} role="tab" aria-selected={category === c.id} className={category === c.id ? 'active' : ''}
                  onClick={() => { setCategory(c.id); setBrowse(null); setLabel(c.id === 'alphabet' ? 'A' : c.id === 'background' ? '_IDLE' : '') }}>
                  {c.label}
                </button>
              ))}
            </div>
            <p className="muted small mt-sm">{catInfo.hint}</p>

            {category === 'alphabet' ? (
              <div className="letter-grid">
                {LETTERS.map(l => {
                  const n = labelCounts[l] ?? 0
                  return (
                    <button key={l} className={`letter ${label === l ? 'active' : ''} ${n >= target ? 'done' : ''}`} onClick={() => setLabel(l)}>
                      <span>{l}</span>
                      <small>{n}</small>
                    </button>
                  )
                })}
              </div>
            ) : (
              <div className="field mt">
                <label>{category === 'sentence' ? 'Gloss sequence (in signing order)' : 'Sign label'}</label>
                <input className="input" value={label} onChange={e => setLabel(e.target.value)} list="label-suggestions"
                  placeholder={category === 'sentence' ? 'e.g. HELLO YOU NAME WHAT' : category === 'background' ? '_IDLE' : 'e.g. THANK-YOU'} />
                <datalist id="label-suggestions">
                  {[...new Set([...Object.keys(labelCounts).map(l => l.replace(/\+/g, ' ')), ...(category === 'word' ? SUGGESTED_WORDS : [])])].map(l => <option key={l} value={l} />)}
                </datalist>
                {category === 'word' && (
                  <div className="examples mt-sm">
                    {SUGGESTED_WORDS.slice(0, 10).map(w => <button key={w} className="example sm" onClick={() => setLabel(w)}>{w}</button>)}
                  </div>
                )}
              </div>
            )}

            <div className="progress-line mt">
              <div className="row between"><span><strong>{normLabel || '—'}</strong>: {currentCount} / {target} samples</span><span className="muted small">{Math.round((currentCount / target) * 100)}%</span></div>
              <div className="bar"><span style={{ width: `${Math.min(100, (currentCount / target) * 100)}%` }} /></div>
            </div>

            <div className="form-grid mt">
              <div className="field">
                <label>Duration</label>
                <div className="segmented">
                  <button className={durationMode === 'fixed' ? 'active' : ''} onClick={() => setDurationMode('fixed')}>Fixed</button>
                  <button className={durationMode === 'manual' ? 'active' : ''} onClick={() => setDurationMode('manual')}>Manual stop</button>
                </div>
              </div>
              {durationMode === 'fixed' && (
                <div className="field">
                  <label>Seconds · {seconds}s</label>
                  <input type="range" min={1} max={category === 'sentence' ? 12 : 5} step={0.5} value={seconds} onChange={e => setSeconds(+e.target.value)} />
                </div>
              )}
              <div className="field">
                <label>Signer name (optional)</label>
                <input className="input sm" value={signer} onChange={e => setSigner(e.target.value)} placeholder="for signer-independent evaluation" />
              </div>
              <div className="field">
                <label>Target samples per class</label>
                <input className="input sm" type="number" min={1} max={500} value={target} onChange={e => setTarget(Math.max(1, +e.target.value || 1))} />
              </div>
            </div>
            <div className="row gap wrap mt-sm">
              <label className="switch"><input type="checkbox" checked={countdownOn} onChange={e => setCountdownOn(e.target.checked)} /><span>3-second countdown</span></label>
              <label className="switch"><input type="checkbox" checked={autoSave} onChange={e => setAutoSave(e.target.checked)} /><span>Auto-save (skip review)</span></label>
            </div>
          </Card>

          <Card title="Collected samples" subtitle={`${summary?.categories[category]?.count ?? 0} in “${catInfo.label}”`}>
            {sortedLabels.length === 0 ? (
              <Empty icon={<Database size={22} />} title="No samples yet">Record your first sample using the recorder.</Empty>
            ) : (
              <div className="class-list">
                {sortedLabels.map(([l, n]) => (
                  <button key={l} className={`class-row ${browse === l ? 'active' : ''}`} onClick={() => openLabel(l)}>
                    <span className="class-name">{l.replace(/\+/g, ' ')}</span>
                    <span className="bar sm"><span style={{ width: `${Math.min(100, (n / target) * 100)}%` }} /></span>
                    <span className="class-count">{n}</span>
                  </button>
                ))}
              </div>
            )}

            {browse && (
              <div className="samples">
                <div className="row between">
                  <h4>{browse.replace(/\+/g, ' ')} · {samples.length} samples</h4>
                  <button className="icon-btn sm" onClick={() => setBrowse(null)} aria-label="Close"><X size={14} /></button>
                </div>
                {preview && <div className="sample-preview"><LandmarkPreview anim={preview.anim} /></div>}
                <ul>
                  {samples.map(s => (
                    <li key={s.id}>
                      <div>
                        <span className="mono small">{s.id}</span>
                        <span className="muted small"> · {s.num_frames} frames · {s.duration_s}s · hands {Math.round(s.hand_ratio * 100)}%{s.signer ? ` · ${s.signer}` : ''}</span>
                      </div>
                      {confirmId === s.id ? (
                        <div className="row gap-sm">
                          <span className="small warn-text">Delete this sample?</span>
                          <button className="btn danger xs" onClick={() => del(s.id)}><Check size={13} /> Delete</button>
                          <button className="btn secondary xs" onClick={() => setConfirmId(null)}>Cancel</button>
                        </div>
                      ) : (
                        <div className="row gap-sm">
                          <button className="icon-btn sm" onClick={() => showPreview(s.id)} title="Preview landmarks" aria-label="Preview"><Eye size={14} /></button>
                          {category !== 'sentence' && category !== 'background' && (
                            <button className="icon-btn sm" onClick={() => toAnimation(s)} title="Use as sign animation (unverified)" aria-label="Use as animation"><Clapperboard size={14} /></button>
                          )}
                          <button className="icon-btn sm danger" onClick={() => setConfirmId(s.id)} title="Delete" aria-label="Delete"><Trash2 size={14} /></button>
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}
