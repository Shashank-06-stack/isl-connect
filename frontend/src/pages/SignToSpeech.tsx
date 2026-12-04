import {
  AlertTriangle, Camera, CameraOff, Check, Copy, Eraser, Hand, Info, MessageSquarePlus, Pause, Play, Plus,
  Settings2, Square, Undo2, Volume2, X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useSystem } from '../App'
import CameraView from '../components/CameraView'
import { Banner, Card, Empty, Meter, Pill } from '../components/ui'
import { useCamera } from '../hooks/useCamera'
import { useLandmarkStream } from '../hooks/useLandmarkStream'
import { useSpeechSynthesis } from '../hooks/useSpeech'
import { api } from '../lib/api'
import type { FrameMessage, GlossToTextResult, LivePrediction, OverlayLandmarks } from '../lib/types'

interface Entry { id: number; gloss: string; confidence: number; source: string }
interface Turn { id: number; glosses: string[]; text: string; at: string; fallback: boolean }

let nextId = 1

/** Hands lowered: no hand in view, or every visible wrist down near the hips (well below the signing space). */
function handsLowered(m: FrameMessage): boolean {
  const lh = m.landmarks?.left_hand, rh = m.landmarks?.right_hand
  if (!lh && !rh) return true
  const p = m.landmarks?.pose
  if (!p || (p[11]?.[2] ?? 0) < 0.5 || (p[12]?.[2] ?? 0) < 0.5) return false
  const a = m.aspect || 9 / 16 // y is normalised by height, x by width
  const sw = Math.abs(p[11][0] - p[12][0])
  if (sw < 1e-3) return false
  const shY = ((p[11][1] + p[12][1]) / 2) * a
  const low = (h: typeof lh) => !h || (h[0][1] * a - shY) / sw > 1.2
  return low(lh) && low(rh)
}

export default function SignToSpeech() {
  const { status: sys } = useSystem()
  const cam = useCamera()
  const [landmarks, setLandmarks] = useState<OverlayLandmarks | null>(null)
  const [hands, setHands] = useState({ left: false, right: false, pose: false })
  const [live, setLive] = useState<LivePrediction | null>(null)
  const [partial, setPartial] = useState<string[]>([])
  const [engineState, setEngineState] = useState<string>('idle')
  const [lowered, setLowered] = useState(false)
  const [entries, setEntries] = useState<Entry[]>([])
  const [result, setResult] = useState<GlossToTextResult | null>(null)
  const [nlpError, setNlpError] = useState<string | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [copied, setCopied] = useState(false)
  const [autoSpeak, setAutoSpeak] = useState(() => {
    try { return localStorage.getItem('isl.autoSpeak') !== '0' } catch { return true }
  })
  // continuous conversation: a longer pause finishes the sentence (spoken + saved) and starts the next one
  const [autoSentence, setAutoSentence] = useState(() => {
    try { return localStorage.getItem('isl.autoSentence') !== '0' } catch { return true }
  })
  const [pauseSec, setPauseSec] = useState(() => {
    try { return Number(localStorage.getItem('isl.sentencePause')) || 2 } catch { return 2 }
  })
  const remember = (k: string, v: string) => { try { localStorage.setItem(k, v) } catch { /* storage unavailable */ } }
  const [showOverlay, setShowOverlay] = useState(true)
  const [showCaptions, setShowCaptions] = useState(() => {
    try { return localStorage.getItem('isl.captions') !== '0' } catch { return true }
  })
  const [showSettings, setShowSettings] = useState(false)
  const [manual, setManual] = useState('')
  const [framing, setFraming] = useState<'ok' | 'too_close' | 'no_body'>('ok')
  const framingScore = useRef({ too_close: 0, no_body: 0 })
  const tts = useSpeechSynthesis()
  const pendingSpeak = useRef(false)

  const onFrame = useCallback((m: FrameMessage) => {
    setLandmarks(m.landmarks)
    setHands({ left: m.hands.left, right: m.hands.right, pose: m.pose })
    setEngineState(m.state ?? 'idle')
    setLowered(handsLowered(m))
    // framing hint, smoothed so it does not flicker (shown after ~1 s, hidden after ~1 s)
    const f = framingScore.current
    f.too_close = Math.max(0, Math.min(20, f.too_close + (m.framing === 'too_close' ? 1 : -1)))
    f.no_body = Math.max(0, Math.min(20, f.no_body + (m.framing === 'no_body' ? 1 : -1)))
    setFraming(f.too_close > 10 ? 'too_close' : f.no_body > 10 ? 'no_body' : 'ok')
    if (m.live !== undefined) setLive(m.live ?? null)
    setPartial(m.partial ?? [])
    if (m.state === 'idle') setLive(null)
    if (m.commits?.length) {
      setEntries(prev => [...prev, ...m.commits!.map(c => ({ id: nextId++, gloss: c.gloss, confidence: c.confidence, source: c.source }))])
    }
    if (m.segment_ended && m.commits?.length) pendingSpeak.current = true
  }, [])

  const stream = useLandmarkStream({ videoRef: cam.videoRef, active: cam.status === 'on', mode: 'recognize', onFrame })
  const threshold = stream.engine?.confidence_threshold ?? 0.7
  const glosses = useMemo(() => entries.map(e => e.gloss), [entries])

  // NLP: gloss sequence -> English (debounced)
  useEffect(() => {
    if (!glosses.length) { setResult(null); return }
    const id = setTimeout(() => {
      api.glossToText(glosses).then(r => { setResult(r); setNlpError(null) }).catch(e => setNlpError(e.message))
    }, 250)
    return () => clearTimeout(id)
  }, [glosses])

  useEffect(() => {
    if (autoSpeak && !autoSentence && pendingSpeak.current && result?.text) {
      pendingSpeak.current = false
      tts.speak(result.text)
    }
  }, [result, autoSpeak, autoSentence, tts])

  // finish the sentence after a pause: translate, speak, keep it in the conversation, start a new sentence
  const entriesRef = useRef(entries)
  entriesRef.current = entries
  // the speech hook returns a new object on every render (about 12 times a second while the camera runs);
  // reading it through a ref keeps finishSentence stable, otherwise the pause timers below restart forever
  const ttsRef = useRef(tts)
  ttsRef.current = tts
  const finishing = useRef(false)
  const finishSentence = useCallback(async (speak: boolean) => {
    const done = entriesRef.current
    if (!done.length || finishing.current) return
    finishing.current = true
    try {
      const gl = done.map(e => e.gloss)
      const r = await api.glossToText(gl)
      if (!r.text) return
      const ids = new Set(done.map(e => e.id))
      setTurns(t => [{ id: nextId++, glosses: gl, text: r.text, at: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }), fallback: r.is_fallback }, ...t])
      setEntries(cur => cur.filter(e => !ids.has(e.id))) // signs made meanwhile start the next sentence
      setFlash(r.text)
      if (speak) ttsRef.current.speak(r.text)
    } catch (e) {
      setNlpError((e as Error).message)
    } finally {
      finishing.current = false
    }
  }, [])
  const [flash, setFlash] = useState<string | null>(null)
  useEffect(() => {
    if (!flash) return
    const id = setTimeout(() => setFlash(null), 5000)
    return () => clearTimeout(id)
  }, [flash])
  const [countdown, setCountdown] = useState(false)
  useEffect(() => {
    setCountdown(false)
    if (!autoSentence || cam.status !== 'on' || engineState === 'signing' || !entries.length) return
    const show = setTimeout(() => setCountdown(true), 300)
    const id = setTimeout(() => { setCountdown(false); finishSentence(autoSpeak) }, pauseSec * 1000)
    return () => { clearTimeout(id); clearTimeout(show) }
  }, [autoSentence, cam.status, engineState, entries, pauseSec, autoSpeak, finishSentence])
  // hands lowered: the sentence is finished straight away (once the last sign has been recognised)
  useEffect(() => {
    if (!autoSentence || cam.status !== 'on' || !lowered || engineState === 'signing' || !entries.length) return
    const id = setTimeout(() => { setCountdown(false); finishSentence(autoSpeak) }, 400)
    return () => clearTimeout(id)
  }, [autoSentence, cam.status, lowered, engineState, entries, autoSpeak, finishSentence])

  const stopCamera = () => { cam.stop(); setLandmarks(null); setLive(null) }
  const clear = () => { setEntries([]); setResult(null); stream.reset(); tts.stop() }
  const undo = () => setEntries(e => e.slice(0, -1))
  const remove = (id: number) => setEntries(e => e.filter(x => x.id !== id))
  const addManual = () => {
    const g = manual.trim().toUpperCase().replace(/\s+/g, '-')
    if (!g) return
    setEntries(e => [...e, { id: nextId++, gloss: g, confidence: 1, source: 'manual' }])
    setManual('')
  }
  const copy = async () => {
    if (!result?.text) return
    try {
      await navigator.clipboard.writeText(result.text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch { /* clipboard blocked */ }
  }
  const commitTurn = () => {
    if (!result?.text) return
    setTurns(t => [{ id: nextId++, glosses, text: result.text, at: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }), fallback: result.is_fallback }, ...t])
    clear()
  }

  const noModel = sys && !sys.models.any_loaded
  const camTone = cam.status === 'on' ? 'success' : cam.status === 'requesting' ? 'info' : cam.status === 'off' ? 'neutral' : 'danger'
  const connTone = stream.status === 'ready' ? 'success' : stream.status === 'connecting' ? 'info' : stream.status === 'idle' ? 'neutral' : 'danger'
  const detectTone = hands.left || hands.right ? 'success' : hands.pose ? 'warning' : 'neutral'
  const detectLabel = hands.left || hands.right
    ? `Hands: ${[hands.left && 'left', hands.right && 'right'].filter(Boolean).join(' + ')}`
    : hands.pose ? 'Body only, raise your hands' : 'No signer detected'

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1><Hand size={26} /> Sign to Speech</h1>
          <p className="muted">Sign in front of the camera, one sign after another. Lower your hands when the sentence is done: it is spoken aloud, saved in the conversation, and the next sentence starts.</p>
        </div>
      </div>

      {noModel && (
        <Banner tone="warning" icon={<AlertTriangle size={18} />}>
          <strong>Recognition model not trained yet. Please collect data and train the model.</strong>{' '}
          Landmark tracking still works. <Link to="/dataset">Collect data</Link> · <Link to="/status">Train a model</Link>
        </Banner>
      )}

      <div className="split">
        {/* LEFT: camera */}
        <div className="col">
          <Card
            title="Live camera"
            icon={<Camera size={18} />}
            actions={
              <button className={`icon-btn ${showSettings ? 'active' : ''}`} onClick={() => setShowSettings(s => !s)} aria-label="Recognition settings"><Settings2 size={18} /></button>
            }
          >
            <CameraView
              videoRef={cam.videoRef}
              status={cam.status}
              landmarks={landmarks}
              showOverlay={showOverlay}
              badge={cam.status === 'on' && (
                <span className={`rec-state ${engineState}`}>{engineState === 'signing' ? 'Signing…' : engineState === 'no_model' ? 'Tracking only' : 'Ready'}</span>
              )}
            >
              {cam.status === 'on' && (stream.engine?.spelling || framing !== 'ok') && (
                <div className="cam-hint" role="status">
                  {stream.engine?.spelling
                    ? 'Fingerspelling mode is on: only letters A–Z are recognised'
                    : framing === 'too_close'
                      ? 'Move back: your waist and both hands (resting at your sides) should be in view'
                      : 'Show your head and shoulders to the camera'}
                </div>
              )}
              {showCaptions && cam.status === 'on' && (
                <>
                  {/* what the model currently sees (before it is committed) */}
                  {stream.effectiveMode === 'ctc' && partial.length > 0 ? (
                    <div className="cam-live"><span className="cam-live-label">{partial.join(' ')}</span><span className="cam-live-sub">…</span></div>
                  ) : live && !live.background && engineState === 'signing' ? (
                    <div className={`cam-live ${live.confidence >= threshold ? 'sure' : ''}`}>
                      <span className="cam-live-label">{live.label}</span>
                      <span className="cam-live-sub">{Math.round(live.confidence * 100)}%</span>
                    </div>
                  ) : null}
                  {/* subtitles: recognised signs + English */}
                  {(entries.length > 0 || partial.length > 0) && (
                    <div className="cam-captions" aria-live="polite">
                      <div className="cam-glosses">
                        {entries.slice(-6).map((e, i, arr) => (
                          <span key={e.id} className={i === arr.length - 1 ? 'latest' : ''}>{e.gloss}</span>
                        ))}
                        {partial.map((g, i) => <span key={`p${i}`} className="partial">{g}</span>)}
                      </div>
                      {result?.text && <div className="cam-english">{result.text}</div>}
                    </div>
                  )}
                  {/* the sentence just finished stays on screen for a moment */}
                  {entries.length === 0 && partial.length === 0 && flash && (
                    <div className="cam-captions" aria-live="polite"><div className="cam-english">{flash}</div></div>
                  )}
                </>
              )}
            </CameraView>
            {cam.error && <Banner tone="danger" icon={<CameraOff size={16} />}>{cam.error}</Banner>}
            {stream.error && cam.status === 'on' && <Banner tone="danger">{stream.error}</Banner>}

            <div className="row gap wrap mt">
              {cam.status !== 'on' ? (
                <button className="btn primary" onClick={cam.start} disabled={cam.status === 'requesting' || cam.status === 'unsupported'}>
                  <Camera size={16} /> Start camera
                </button>
              ) : (
                <button className="btn danger-soft" onClick={stopCamera}><Square size={14} /> Stop camera</button>
              )}
              <label className="switch">
                <input type="checkbox" checked={showOverlay} onChange={e => setShowOverlay(e.target.checked)} />
                <span>Show landmarks</span>
              </label>
              <label className="switch">
                <input type="checkbox" checked={showCaptions} onChange={e => {
                  setShowCaptions(e.target.checked)
                  try { localStorage.setItem('isl.captions', e.target.checked ? '1' : '0') } catch { /* storage unavailable */ }
                }} />
                <span>Captions on video</span>
              </label>
              <label className="switch" title={sys?.models.alphabet?.loaded ? 'Recognise A–Z / 0–9 hand shapes' : 'Fingerspelling model not trained'}>
                <input type="checkbox" checked={Boolean(stream.engine?.spelling)} disabled={!sys?.models.alphabet?.loaded}
                  onChange={e => stream.updateEngine({ spelling: e.target.checked })} />
                <span>Fingerspelling mode</span>
              </label>
            </div>

            <div className="status-grid">
              <div><span className="label">Camera</span><Pill tone={camTone}>{cam.status === 'on' ? 'Active' : cam.status}</Pill></div>
              <div><span className="label">Recognition server</span><Pill tone={connTone}>{stream.status === 'ready' ? `Live · ${stream.fps} fps` : stream.status}</Pill></div>
              <div><span className="label">Sign detection</span><Pill tone={detectTone}>{cam.status === 'on' ? detectLabel : '—'}</Pill></div>
              <div><span className="label">Model</span><Pill tone={stream.effectiveMode ? 'accent' : 'neutral'}>{stream.engine?.spelling && stream.effectiveMode ? 'Fingerspelling A–Z' : stream.effectiveMode === 'ctc' ? 'Continuous (CTC)' : stream.effectiveMode === 'isolated' ? 'Isolated + segmentation' : 'Not loaded'}</Pill></div>
            </div>

            <div className="live">
              <div className="live-head">
                <span className="label">Current prediction</span>
                <span className="muted small">{stream.status === 'ready' ? `${stream.latency.toFixed(0)} ms / frame` : ''}</span>
              </div>
              {stream.effectiveMode === 'ctc' && partial.length > 0 ? (
                <div className="live-main"><span className="live-label">{partial.join(' ')}</span><span className="muted small">partial hypothesis</span></div>
              ) : live ? (
                <>
                  <div className="live-main">
                    <span className={`live-label ${live.background ? 'muted' : ''}`}>{live.background ? 'no sign' : live.label}</span>
                    <span className="live-conf">{Math.round(live.confidence * 100)}%</span>
                  </div>
                  <Meter value={live.confidence} threshold={threshold} />
                  <div className="topk">
                    {live.top.slice(1).map(t => <span key={t.label} className="muted small">{t.label} {Math.round(t.confidence * 100)}%</span>)}
                  </div>
                </>
              ) : (
                <div className="live-main"><span className="muted">{cam.status === 'on' ? (noModel ? 'No model loaded' : 'Waiting for signs…') : 'Start the camera to begin'}</span></div>
              )}
            </div>

            {showSettings && (
              <div className="settings">
                <div className="field">
                  <label>Recognition mode</label>
                  <div className="segmented">
                    {(['auto', 'isolated', 'ctc'] as const).map(m => (
                      <button key={m} className={stream.engine?.mode === m ? 'active' : ''} onClick={() => stream.updateEngine({ mode: m })}
                        disabled={(m === 'ctc' && !sys?.models.ctc.loaded) || (m === 'isolated' && !sys?.models.isolated.loaded)}
                        title={m === 'ctc' ? 'Whole sentences without pauses (sentence model, less accurate on single words)' : 'Single signs, committed one by one (word model)'}>
                        {m === 'auto' ? 'Auto' : m === 'isolated' ? 'Words' : 'Sentences (CTC)'}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="field">
                  <label>Confidence threshold · {Math.round(threshold * 100)}%</label>
                  <input type="range" min={0.3} max={0.95} step={0.05} value={threshold} onChange={e => stream.updateEngine({ confidence_threshold: +e.target.value })} />
                </div>
                <div className="field">
                  <label>Stability (consecutive agreeing predictions) · {stream.engine?.stable_predictions ?? 3}</label>
                  <input type="range" min={1} max={8} step={1} value={stream.engine?.stable_predictions ?? 3} onChange={e => stream.updateEngine({ stable_predictions: +e.target.value })} />
                </div>
                <div className="field">
                  <label>Pause that ends a sign (frames without hands) · {stream.engine?.end_idle_frames ?? 6}</label>
                  <input type="range" min={2} max={20} step={1} value={stream.engine?.end_idle_frames ?? 6} onChange={e => stream.updateEngine({ end_idle_frames: +e.target.value })} />
                </div>
              </div>
            )}
          </Card>
        </div>

        {/* RIGHT: output */}
        <div className="col">
          <Card
            title="Recognised ISL gloss"
            icon={<Hand size={18} />}
            subtitle={autoSentence
              ? countdown ? 'Finishing the sentence…' : `Sign one sign after another, then lower your hands (or pause ${pauseSec} s): the sentence is spoken and saved`
              : 'Signs are added once, when recognised with enough confidence'}
            actions={<>
              <button className="icon-btn" onClick={undo} disabled={!entries.length} aria-label="Undo last sign" title="Undo last"><Undo2 size={17} /></button>
              <button className="icon-btn" onClick={clear} disabled={!entries.length} aria-label="Clear" title="Clear"><Eraser size={17} /></button>
            </>}
          >
            <div className="gloss-box" aria-live="polite">
              {entries.length === 0 ? (
                <span className="muted">Recognised signs will appear here…</span>
              ) : entries.map(e => (
                <span key={e.id} className={`chip ${e.source === 'manual' ? 'chip-manual' : ''}`} title={`${e.source} · ${Math.round(e.confidence * 100)}%`}>
                  {e.gloss}
                  <button onClick={() => remove(e.id)} aria-label={`Remove ${e.gloss}`}><X size={12} /></button>
                </span>
              ))}
              {partial.length > 0 && partial.map((p, i) => <span key={`p${i}`} className="chip chip-partial">{p}</span>)}
            </div>
            <div className="row gap mt-sm">
              <input className="input sm" placeholder="Correct or add a sign manually (e.g. THANK-YOU)" value={manual}
                onChange={e => setManual(e.target.value)} onKeyDown={e => e.key === 'Enter' && addManual()} />
              <button className="btn secondary sm" onClick={addManual} disabled={!manual.trim()}><Plus size={15} /> Add</button>
            </div>
          </Card>

          <Card
            title="Translated English"
            icon={<Volume2 size={18} />}
            actions={result && <Pill tone={result.is_fallback ? 'warning' : 'success'} title={result.provider}>{result.is_fallback ? 'Fallback NLP' : result.provider}</Pill>}
          >
            <div className="sentence" aria-live="polite">
              {result?.text ? <p>{result.text}</p> : <p className="muted">The English sentence will appear here.</p>}
            </div>
            {nlpError && <Banner tone="danger">{nlpError}</Banner>}
            {result?.is_fallback && (
              <p className="note"><Info size={14} /> Generated by the rule-based fallback, so it is an approximation and not a full ISL grammar translation.
                {result.notes.length > 1 && <> {result.notes.slice(1).join(' ')}</>}</p>
            )}
            <div className="tts-bar">
              <div className="row gap wrap">
                {tts.state === 'speaking' ? (
                  <button className="btn primary" onClick={tts.pause}><Pause size={16} /> Pause</button>
                ) : tts.state === 'paused' ? (
                  <button className="btn primary" onClick={tts.resume}><Play size={16} /> Resume</button>
                ) : (
                  <button className="btn primary" onClick={() => result && tts.speak(result.text)} disabled={!result?.text || !tts.supported}><Volume2 size={16} /> Speak</button>
                )}
                {tts.state !== 'idle' && <button className="btn secondary" onClick={tts.stop}><Square size={14} /> Stop</button>}
                <button className="btn secondary" onClick={copy} disabled={!result?.text}>{copied ? <Check size={16} /> : <Copy size={16} />} {copied ? 'Copied' : 'Copy'}</button>
                <button className="btn secondary" onClick={commitTurn} disabled={!result?.text}><MessageSquarePlus size={16} /> Add to conversation</button>
              </div>
              <div className="row gap wrap mt-sm">
                <label className="switch" title="Sign several signs in a row; a longer pause ends the sentence, which is spoken and saved, and the next sentence starts">
                  <input type="checkbox" checked={autoSentence} onChange={e => { setAutoSentence(e.target.checked); remember('isl.autoSentence', e.target.checked ? '1' : '0') }} />
                  <span>Continuous conversation</span>
                </label>
                {autoSentence && (
                  <select className="select sm" value={pauseSec} aria-label="Pause that ends a sentence"
                    onChange={e => { setPauseSec(+e.target.value); remember('isl.sentencePause', e.target.value) }}>
                    {[1.5, 2, 3, 4, 5].map(s => <option key={s} value={s}>sentence ends after a {s} s pause</option>)}
                  </select>
                )}
                <label className="switch"><input type="checkbox" checked={autoSpeak} onChange={e => { setAutoSpeak(e.target.checked); remember('isl.autoSpeak', e.target.checked ? '1' : '0') }} /><span>{autoSentence ? 'Speak each finished sentence' : 'Auto-speak when the signer pauses'}</span></label>
                {tts.voices.length > 0 && (
                  <select className="select sm" value={tts.voiceURI} onChange={e => tts.setVoiceURI(e.target.value)} aria-label="Voice">
                    {tts.voices.map(v => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}
                  </select>
                )}
                <select className="select sm" value={tts.rate} onChange={e => tts.setRate(+e.target.value)} aria-label="Speech rate">
                  {[0.75, 1, 1.25].map(r => <option key={r} value={r}>{r}× speed</option>)}
                </select>
              </div>
              {!tts.supported && <p className="note">Text-to-speech is not supported in this browser.</p>}
            </div>
          </Card>

          <Card title="Conversation" subtitle="Finished sentences from this session" actions={turns.length > 0 && <button className="btn ghost sm" onClick={() => setTurns([])}>Clear</button>}>
            {turns.length === 0 ? (
              <Empty title="No messages yet">Use “Add to conversation” to keep a sentence here.</Empty>
            ) : (
              <ul className="turns">
                {turns.map(t => (
                  <li key={t.id}>
                    <div className="turn-text">{t.text}</div>
                    <div className="turn-meta">
                      <span className="mono">{t.glosses.join(' ')}</span>
                      <span>{t.at}</span>
                      <button className="icon-btn sm" onClick={() => tts.speak(t.text)} aria-label="Speak again"><Volume2 size={14} /></button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}
