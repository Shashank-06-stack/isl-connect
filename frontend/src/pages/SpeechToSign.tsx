import { AlertTriangle, Eraser, Info, Languages, Loader2, Mic, MicOff, MessageSquareText, PlayCircle, Send } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import AvatarPlayer from '../components/AvatarPlayer'
import { Banner, Card, Pill } from '../components/ui'
import { useSpeechRecognition } from '../hooks/useSpeech'
import { api } from '../lib/api'
import type { PlaylistItem, TextToGlossResult } from '../lib/types'

const EXAMPLES = ['Hello, how are you?', 'What is your name?', 'I am going to college tomorrow.', 'Where is the toilet?', 'Thank you very much!']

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

  const stt = useSpeechRecognition(useCallback((final: string) => {
    setText(t => (t.trim() ? `${t.trim()} ${final}` : final))
  }, []))

  const translate = async (input = text) => {
    if (!input.trim()) return
    if (stt.state === 'listening') stt.stop()
    setLoading(true)
    setError(null)
    setDemo(false)
    try {
      const r = await api.textToGloss(input, spellMissing)
      setTranslation(r.translation)
      setPlaylist(r.playlist)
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
                disabled={!stt.supported}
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
              <button className="btn secondary" onClick={() => { setText(''); setTranslation(null); setPlaylist([]) }} disabled={!text && !playlist.length}>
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
            <AvatarPlayer items={playlist} onActiveItem={setActive} />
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
