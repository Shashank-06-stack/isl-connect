import { AlertTriangle, BadgeCheck, Database, Pause, Play, RotateCcw, ShieldAlert, SkipBack, SkipForward } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { loadSkeletal } from '../lib/api'
import { animDuration, blendFrames, computeFraming, frameTimes, neutralFrame, sampleAnimation, trueProportions, type Framing } from '../lib/draw'
import type { PlaylistItem, SignAsset, SkeletalAnimation, SkeletalFrame } from '../lib/types'
import AvatarCanvas from './AvatarCanvas'

const Avatar3D = lazy(() => import('./Avatar3D'))
type View = '2d' | '3d'
function initialView(): View {
  try { return localStorage.getItem('isl.avatarView') === '2d' ? '2d' : '3d' } catch { return '3d' }
}

interface Step {
  label: string          // what is being signed (gloss or letter)
  parent: string | null  // fingerspelled word the letter belongs to
  itemIndex: number
  asset: SignAsset | null
  nonmanual: string | null
  source: string
}

const MISSING_MS = 1700
const GAP_MS = 200    // hold at the end of a sign
const BLEND_MS = 300  // ease from the previous sign's last pose into the next sign (no jumps)
const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5]

export function buildSteps(items: PlaylistItem[]): Step[] {
  const steps: Step[] = []
  for (const it of items) {
    if (it.kind === 'fingerspell' && it.letters?.length) {
      for (const l of it.letters) {
        steps.push({ label: l.letter, parent: it.gloss, itemIndex: it.index, asset: l.asset, nonmanual: it.nonmanual, source: it.source })
      }
    } else {
      steps.push({ label: it.gloss, parent: null, itemIndex: it.index, asset: it.asset ?? null, nonmanual: it.nonmanual, source: it.source })
    }
  }
  return steps
}

interface Props {
  items: PlaylistItem[]
  autoPlay?: boolean
  onActiveItem?: (index: number | null) => void
  /** called when the whole playlist has been signed (used to play queued sentences one after another) */
  onFinished?: () => void
}

export default function AvatarPlayer({ items, autoPlay = true, onActiveItem, onFinished }: Props) {
  const steps = useMemo(() => buildSteps(items), [items])
  const [idx, setIdx] = useState(0)
  const [t, setT] = useState(0) // ms elapsed in current step
  const [playing, setPlaying] = useState(false)
  const [finished, setFinished] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [anim, setAnim] = useState<SkeletalAnimation | null>(null)
  const [animError, setAnimError] = useState<string | null>(null)
  const [videoFrac, setVideoFrac] = useState(0)
  const videoRef = useRef<HTMLVideoElement>(null)
  const [view, setViewState] = useState<View>(initialView)
  const setView = (v: View) => { setViewState(v); try { localStorage.setItem('isl.avatarView', v) } catch { /* ignore */ } }
  const renderAvatar = (f: SkeletalFrame, fr: Framing, nm?: string | null, dim?: boolean, focusHands?: boolean) =>
    view === '3d'
      ? <Suspense fallback={<div className="avatar-3d" />}><Avatar3D frame={f} framing={fr} nonmanual={nm} dim={dim} focusHands={focusHands} /></Suspense>
      : <AvatarCanvas frame={f} framing={fr} nonmanual={nm} dim={dim} focusHands={focusHands} />
  const viewToggle = (
    <div className="segmented view-toggle" role="group" aria-label="Avatar view">
      <button className={view === '2d' ? 'active' : ''} onClick={() => setView('2d')}>2D</button>
      <button className={view === '3d' ? 'active' : ''} onClick={() => setView('3d')}>3D</button>
    </div>
  )

  const step: Step | undefined = steps[idx]
  const kind: 'video' | 'skeletal' | 'missing' | 'none' = !step ? 'none' : !step.asset ? 'missing' : step.asset.type
  const ready = kind === 'missing' || (kind === 'skeletal' && anim !== null) || kind === 'video'
  const duration = kind === 'missing' ? MISSING_MS : kind === 'skeletal' && anim ? animDuration(anim) * 1000 : 0

  // reset when a new playlist arrives
  useEffect(() => {
    setIdx(0); setT(0); setFinished(false)
    setPlaying(autoPlay && steps.length > 0)
  }, [steps, autoPlay])

  useEffect(() => { onActiveItem?.(step && (playing || t > 0) ? step.itemIndex : null) }, [step, playing, t, onActiveItem])

  const onFinishedRef = useRef(onFinished)
  onFinishedRef.current = onFinished
  useEffect(() => { if (finished) onFinishedRef.current?.() }, [finished])

  // fetch every animation of the sentence up front, so the avatar never waits between signs
  useEffect(() => {
    for (const s of steps) if (s.asset?.type === 'skeletal' && s.asset.url) loadSkeletal(s.asset.url).catch(() => undefined)
  }, [steps])

  // load skeletal data for the current step
  useEffect(() => {
    setAnim(null)
    setAnimError(null)
    if (kind !== 'skeletal' || !step?.asset?.url) return
    let alive = true
    loadSkeletal(step.asset.url)
      .then(a => { if (alive) setAnim(trueProportions(a)) })
      .catch(e => { if (alive) setAnimError(String(e)) })
    return () => { alive = false }
  }, [kind, step])

  const advance = useCallback(() => {
    setT(0)
    setVideoFrac(0)
    setIdx(i => {
      if (i < steps.length - 1) return i + 1
      setPlaying(false)
      setFinished(true)
      return i
    })
  }, [steps.length])

  // clock for skeletal + missing steps
  useEffect(() => {
    if (!playing || !ready || kind === 'video') return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = (now - last) * speed
      last = now
      setT(prev => prev + dt)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, ready, kind, speed, idx])

  useEffect(() => {
    if (kind === 'video' || !ready) return
    if (animError && kind === 'skeletal') { const id = setTimeout(advance, MISSING_MS / speed); return () => clearTimeout(id) }
    if (duration && t >= duration + GAP_MS) advance()
  }, [t, duration, ready, kind, advance, animError, speed])

  // video steps
  useEffect(() => {
    const v = videoRef.current
    if (!v || kind !== 'video') return
    v.playbackRate = speed
    if (playing) v.play().catch(() => undefined)
    else v.pause()
  }, [playing, speed, kind, idx])

  const go = (i: number) => {
    setIdx(Math.max(0, Math.min(steps.length - 1, i)))
    setT(0); setVideoFrac(0); setFinished(false)
  }
  const replay = () => { go(0); setPlaying(true) }
  const toggle = () => {
    if (finished) return replay()
    setPlaying(p => !p)
  }

  // frame to draw: each sign eases in from the last pose shown, and the pose is held while a sign loads
  const animFraming = useMemo(() => computeFraming(anim), [anim])
  const lastDrawn = useRef<{ f: SkeletalFrame; fr: Framing } | null>(null)
  const blendFrom = useRef<{ f: SkeletalFrame; fr: Framing } | null>(null)
  const stepKey = useRef<{ steps: Step[]; idx: number } | null>(null)
  if (stepKey.current?.steps !== steps || stepKey.current.idx !== idx) {
    stepKey.current = { steps, idx }
    blendFrom.current = lastDrawn.current
  }
  let frame: SkeletalFrame
  let framing: Framing
  if (kind === 'skeletal' && anim) {
    const cur = sampleAnimation(anim, frameTimes(anim), Math.min(t, duration) / 1000)
    const from = blendFrom.current
    frame = from && t < BLEND_MS ? blendFrames(from.f, from.fr, cur, animFraming, t / BLEND_MS) : cur
    framing = animFraming
  } else if (kind === 'skeletal' && !animError && lastDrawn.current) {
    frame = lastDrawn.current.f
    framing = lastDrawn.current.fr
  } else {
    frame = neutralFrame()
    framing = animFraming
  }
  lastDrawn.current = { f: frame, fr: framing }

  const stepFrac = kind === 'video' ? videoFrac : duration ? Math.min(1, t / duration) : 0
  const overall = steps.length ? (idx + (finished ? 1 : stepFrac)) / steps.length : 0

  if (!steps.length) {
    return (
      <div className="player">
        <div className="stage">
          {renderAvatar(neutralFrame(), computeFraming(null))}
          <div className="stage-top"><span />{viewToggle}</div>
          <div className="stage-caption muted">Translate a message to see it signed{view === '3d' ? ' · drag to rotate' : ''}</div>
        </div>
      </div>
    )
  }

  return (
    <div className="player">
      <div className="stage">
        {kind === 'video' && step?.asset?.url ? (
          <video
            key={step.asset.url + idx}
            ref={videoRef}
            className="stage-video"
            src={step.asset.url}
            muted
            playsInline
            autoPlay={playing}
            onLoadedMetadata={e => { (e.target as HTMLVideoElement).playbackRate = speed }}
            onTimeUpdate={e => { const v = e.target as HTMLVideoElement; setVideoFrac(v.duration ? v.currentTime / v.duration : 0) }}
            onEnded={() => setTimeout(advance, GAP_MS / speed)}
            onError={() => setTimeout(advance, MISSING_MS / speed)}
          />
        ) : (
          renderAvatar(frame, framing, step?.nonmanual, kind === 'missing', Boolean(step?.parent) || /^[A-Z0-9]$/.test(step?.label ?? ''))
        )}

        {kind === 'missing' && (
          <div className="stage-missing">
            <AlertTriangle size={22} />
            <strong>{step?.label}</strong>
            <span>Animation not available for this sign yet.</span>
          </div>
        )}
        {animError && kind === 'skeletal' && (
          <div className="stage-missing"><AlertTriangle size={22} /><strong>{step?.label}</strong><span>Animation file could not be loaded.</span></div>
        )}

        <div className="stage-top">
          {step?.asset && (step.asset.verified
            ? <span className="tag tag-success" title="Reviewed by an ISL signer"><BadgeCheck size={13} /> Verified</span>
            : step.asset.source === 'public-dataset-recording' && !step.asset.demo
              ? <span className="tag tag-info" title={`Real recording of a signer from ${step.asset.author || 'a public ISL dataset'}. Not yet reviewed by an ISL signer in this app.`}><Database size={13} /> Dataset recording</span>
              : <span className="tag tag-warning" title="Not yet reviewed by an ISL signer"><ShieldAlert size={13} /> {step.asset.demo ? 'Format demo – not an ISL sign' : 'Unverified'}</span>)}
          <span className="row gap-sm">{kind !== 'video' && viewToggle}<span className="tag">{idx + 1} / {steps.length}</span></span>
        </div>

        <div className="stage-caption">
          <span className="stage-gloss">{step?.label}</span>
          {step?.parent && <span className="muted">fingerspelling “{step.parent}”</span>}
          {!step?.parent && step?.source && step.source.toUpperCase() !== step.label && <span className="muted">“{step.source}”</span>}
          {step?.nonmanual && <span className="stage-nm">{step.nonmanual}</span>}
        </div>
      </div>

      <div className="progress" aria-label="playback progress">
        {steps.map((s, i) => (
          <button
            key={i}
            className={`progress-seg ${i < idx || finished ? 'done' : ''} ${i === idx && !finished ? 'current' : ''} ${!s.asset ? 'missing' : ''}`}
            onClick={() => go(i)}
            title={`${s.label}${s.asset ? '' : ' (animation missing)'}`}
          >
            {i === idx && !finished && <span className="progress-fill" style={{ width: `${stepFrac * 100}%` }} />}
          </button>
        ))}
      </div>

      <div className="controls">
        <div className="controls-group">
          <button className="icon-btn" onClick={() => go(idx - 1)} disabled={idx === 0} aria-label="Previous sign"><SkipBack size={18} /></button>
          <button className="icon-btn primary lg" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
            {playing ? <Pause size={20} /> : <Play size={20} />}
          </button>
          <button className="icon-btn" onClick={() => go(idx + 1)} disabled={idx >= steps.length - 1} aria-label="Next sign"><SkipForward size={18} /></button>
          <button className="icon-btn" onClick={replay} aria-label="Replay"><RotateCcw size={18} /></button>
        </div>
        <div className="controls-group">
          <span className="muted small">{finished ? 'Finished' : playing ? 'Playing' : 'Paused'} · {Math.round(overall * 100)}%</span>
          <div className="segmented" role="group" aria-label="Playback speed">
            {SPEEDS.map(s => (
              <button key={s} className={s === speed ? 'active' : ''} onClick={() => setSpeed(s)}>{s}×</button>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
