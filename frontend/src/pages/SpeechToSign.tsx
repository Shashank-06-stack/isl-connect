import { AlertTriangle, Eraser, Info, Languages, Loader2, Mic, MicOff, MessageSquareText, PlayCircle, Radio, Send } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import AvatarPlayer from '../components/AvatarPlayer'
import { Banner, Card, Pill } from '../components/ui'
import { useSpeechRecognition } from '../hooks/useSpeech'
import { api } from '../lib/api'
import type { PlaylistItem, TextToGlossResult } from '../lib/types'

const EXAMPLES = ['Hello, how are you?', 'What is your name?', 'I am going to college tomorrow.', 'Where is the toilet?', 'Thank you very much!']

interface Queued { id: number; text: string; translation: TextToGlossResult; playlist: PlaylistItem[] }
interface Heard { id: number; text: string; state: 'translating' | 'queued' | 'signing' | 'done' | 'nothing' }
let seq = 0

export default function SpeechToSign() {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [translation, setTranslation] = useState<TextToGlossResult | null>(null)
  const [playlist, setPlaylist] = useState<PlaylistItem[]>([])
  const [active, setActive] = useState<number | null>(null)
  const [demo, setDemo] = useState(false)
  const [spellMissing, setSpellMissing] = useState(() => {
    try { return localStorage.getItem('isl.spellMissing') !== '0' } catch { return true }
  })

  // live interpreter: every sentence heard is translated and queued; the avatar signs them one after another
  const [live, setLive] = useState(false)
  const liveRef = useRef(false)
  const [queue, setQueue] = useState<Queued[]>([])
  const [heard, setHeard] = useState<Heard[]>([])
  const [busy, setBusy] = useState(false)
  const chain = useRef<Promise<void>>(Promise.resolve())
  const spellRef = useRef(spellMissing)
  spellRef.current = spellMissing
  const mark = (id: number, state: Heard['state']) => setHeard(h => h.map(x => (x.id === id ? { ...x, state } : x)))

  const enqueue = useCallback((phrase: string) => {
    const id = ++seq
    setHeard(h => [{ id, text: phrase, state: 'translating' as const }, ...h].slice(0, 6))
    // translate in the order spoken
    chain.current = chain.current.then(async () => {
      try {
        const r = await api.textToGloss(phrase, spellRef.current)
        if (!r.playlist.length) { mark(id, 'nothing'); return }
        setQueue(q => [...q, { id, text: phrase, translation: r.translation, playlist: r.playlist }])
        mark(id, 'queued')
      } catch (e) {
        mark(id, 'nothing')
        setError((e as Error).message)
      }
    })
  }, [])

  const stt = useSpeechRecognition(useCallback((final: string) => {
    if (!final) return
    if (liveRef.current) enqueue(final)
    else setText(t => (t.trim() ? `${t.trim()} ${final}` : final))
  }, [enqueue]))

  const playingId = useRef<number | null>(null)
  useEffect(() => {
    if (busy || !queue.length) return
    const [next, ...rest] = queue
    setQueue(rest)
    setDemo(false)
    setText(next.text)
    setTranslation(next.translation)
    setPlaylist(next.playlist)
    playingId.current = next.id
    mark(next.id, 'signing')
    setBusy(true)
  }, [busy, queue])
  const onFinished = useCallback(() => {
    if (playingId.current !== null) mark(playingId.current, 'done')
    playingId.current = null
    setBusy(false)
  }, [])

  const toggleLive = () => {
    if (live) {
      liveRef.current = false
      setLive(false)
      stt.stop()
    } else {
      if (stt.state === 'listening') stt.stop()
      liveRef.current = true
      setLive(true)
      setError(null)
      setTimeout(() => stt.start('en-IN', true), 150)
    }
  }
  useEffect(() => { if (live && (stt.state === 'error' || stt.state === 'unsupported')) { liveRef.current = false; setLive(false) } }, [live, stt.state])

  const translate = async (input = text) => {
    if (!input.trim()) return
    if (stt.state === 'listening' && !live) stt.stop()
    setLoading(true)
    setError(null)
    setDemo(false)
    try {
      const r = await api.textToGloss(input, spellMissing)
      setTranslation(r.translation)
      setPlaylist(r.playlist)
      setBusy(r.playlist.length > 0)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const playDemo = async () => {
    try {
      const r = await api.resolveSigns(['_DEMO_FORMAT'])
      setTranslation(null)
      setPlaylist(r.playlist)
      setDemo(true)
    } catch (e) { setError((e as Error).message) }
  }

  // shareable links: /speech-to-sign?text=Hello  ·  /speech-to-sign?demo=1
  const [params] = useSearchParams()
  useEffect(() => {
    const q = params.get('text')
    if (q) { setText(q); translate(q) } else if (params.get('demo')) playDemo()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params])

  const missing = playlist.filter(p => p.status !== 'available')
  const sttLabel = { idle: 'Microphone ready', listening: 'Listening…', error: stt.error ?? 'Error', unsupported: 'Speech input not supported in this browser, so please type instead' }[stt.state]

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1><MessageSquareText size={26} /> Speech to Sign</h1>
          <p className="muted">Type or speak a message. It is converted to an ISL gloss sequence and signed by the avatar.</p>
        </div>
      </div>

      <div className="split split-wide-right">
        <div className="col">
          <Card title="Live interpreter" icon={<Radio size={18} />}
            subtitle="Keeps listening: each sentence you say is signed by the avatar, one after another"
            actions={live && <Pill tone="danger">Live</Pill>}>
            <div className="row gap wrap">
              <button className={`btn ${live ? 'danger-soft' : 'primary'}`} onClick={toggleLive} disabled={!stt.supported}>
                {live ? <MicOff size={16} /> : <Radio size={16} />} {live ? 'Stop live interpreter' : 'Start live interpreter'}
              </button>
              {live && <span className="muted small">{stt.interim ? `Hearing: “${stt.interim}”` : 'Listening… speak in short sentences'}</span>}
              {!stt.supported && <span className="muted small">Speech input is not supported in this browser (use Chrome or Edge).</span>}
            </div>
            {heard.length > 0 && (
              <ul className="notes mt-sm">
                {heard.map(h => (
                  <li key={h.id}>
                    <Pill tone={h.state === 'signing' ? 'success' : h.state === 'done' ? 'neutral' : h.state === 'nothing' ? 'warning' : 'info'}>
                      {h.state === 'translating' ? 'Translating' : h.state === 'queued' ? 'Next' : h.state === 'signing' ? 'Signing' : h.state === 'done' ? 'Signed' : 'No signs'}
                    </Pill>{' '}
                    {h.text}
                  </li>
                ))}
              </ul>
            )}
            {queue.length > 0 && <p className="muted small mt-xs">{queue.length} sentence{queue.length === 1 ? '' : 's'} waiting to be signed</p>}
          </Card>

          <Card title="Your message" icon={<Languages size={18} />}>
            <textarea
              className="textarea"
              rows={6}
              placeholder="Type a message, e.g. “Hello, how are you?”"
              value={text + (stt.interim ? (text ? ' ' : '') + stt.interim : '')}
              onChange={e => setText(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) translate() }}
              aria-label="Message to translate"
              maxLength={2000}
            />
            <div className="mic-row">
              <button
                className={`mic ${stt.state === 'listening' ? 'listening' : ''}`}
                onClick={() => (stt.state === 'listening' ? stt.stop() : stt.start())}
                disabled={!stt.supported || live}
                aria-label={stt.state === 'listening' ? 'Stop listening' : 'Start voice input'}
              >
                {stt.state === 'listening' ? <MicOff size={20} /> : <Mic size={20} />}
              </button>
              <div>
                <Pill tone={stt.state === 'listening' ? 'danger' : stt.state === 'error' ? 'warning' : stt.state === 'unsupported' ? 'neutral' : 'success'}>
                  {stt.state === 'listening' ? 'Listening' : stt.state === 'unsupported' ? 'Unsupported' : stt.state === 'error' ? 'Error' : 'Ready'}
                </Pill>
                <p className="muted small mt-xs">{sttLabel}</p>
              </div>
            </div>
            <div className="row gap wrap mt">
              <button className="btn primary" onClick={() => translate()} disabled={!text.trim() || loading}>
                {loading ? <Loader2 size={16} className="spin" /> : <Send size={16} />} Translate to ISL
              </button>
              <button className="btn secondary" onClick={() => { setText(''); setTranslation(null); setPlaylist([]); setQueue([]); setHeard([]); setBusy(false) }} disabled={!text && !playlist.length}>
                <Eraser size={16} /> Clear
              </button>
              <span className="muted small">Ctrl + Enter to translate</span>
            </div>
            <label className="switch mt-sm" title="Signers often spell a word letter by letter when it has no known sign">
              <input type="checkbox" checked={spellMissing} onChange={e => {
                setSpellMissing(e.target.checked)
                try { localStorage.setItem('isl.spellMissing', e.target.checked ? '1' : '0') } catch { /* storage unavailable */ }
              }} />
              <span>Fingerspell words that have no sign animation yet</span>
            </label>
            {error && <Banner tone="danger">{error}</Banner>}
          </Card>

          <Card title="Try an example">
            <div className="examples">
              {EXAMPLES.map(e => (
                <button key={e} className="example" onClick={() => { setText(e); translate(e) }}>{e}</button>
              ))}
            </div>
          </Card>
        </div>

        <div className="col">
          <Card
            title="ISL avatar"
            subtitle={demo ? 'Format demo: synthetic motion for testing the player. Not an ISL sign.' : undefined}
            actions={translation && <Pill tone={translation.is_fallback ? 'warning' : 'success'} title={translation.provider}>{translation.is_fallback ? 'Fallback NLP' : translation.provider}</Pill>}
          >
            <AvatarPlayer items={playlist} onActiveItem={setActive} onFinished={onFinished} />
            {!playlist.length && (
              <button className="btn ghost sm mt-sm" onClick={playDemo}><PlayCircle size={15} /> Test the player with the format demo (not an ISL sign)</button>
            )}
          </Card>

          {translation && (
            <Card title="Generated ISL gloss sequence" subtitle={`${translation.sentence_type.replace(/-/g, ' ')} · ${playlist.length} sign${playlist.length === 1 ? '' : 's'}`}>
              <div className="gloss-box">
                {playlist.map(p => (
                  <span key={p.index} className={`chip chip-${p.status} ${active === p.index ? 'chip-active' : ''}`}
                    title={p.spelled_fallback ? 'No sign animation yet, so it is fingerspelled letter by letter' : p.status === 'available' ? 'Animation available' : p.status === 'partial' ? 'Some letters missing' : 'Animation not available for this sign yet'}>
                    {p.kind === 'fingerspell' && <span className="chip-kind">FS</span>}
                    {p.gloss}
                  </span>
                ))}
              </div>
              <div className="legend">
                <span><i className="lg-available" /> animation available</span>
                <span><i className="lg-missing" /> animation missing</span>
                <span><span className="chip-kind">FS</span> fingerspelled</span>
              </div>
              {playlist.some(p => p.spelled_fallback) && (
                <Banner tone="info" icon={<Info size={16} />}>
                  <strong>Fingerspelled (no sign animation yet):</strong>{' '}
                  {playlist.filter(p => p.spelled_fallback).map(p => p.gloss).join(', ')}. These words are spelled letter by letter instead of signed.
                </Banner>
              )}
              {missing.length > 0 && (
                <Banner tone="warning" icon={<AlertTriangle size={16} />}>
                  <strong>Animation not available for {missing.length === playlist.length ? 'any of these signs' : 'some signs'} yet:</strong>{' '}
                  {missing.map(m => m.gloss).join(', ')}. These are shown as gloss text only. No substitute gestures are used.
                </Banner>
              )}
              {translation.is_fallback && (
                <ul className="notes">
                  {translation.notes.map((n, i) => <li key={i}><Info size={13} /> {n}</li>)}
                  {translation.dropped_words.length > 0 && <li><Info size={13} /> Words not signed in ISL gloss: {translation.dropped_words.join(', ')}</li>}
                </ul>
              )}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
