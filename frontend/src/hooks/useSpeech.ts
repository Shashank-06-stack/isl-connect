import { useCallback, useEffect, useRef, useState } from 'react'

/* ------------------------------------------------------------ text-to-speech */
export type TtsState = 'idle' | 'speaking' | 'paused'

export function useSpeechSynthesis() {
  const supported = typeof window !== 'undefined' && 'speechSynthesis' in window
  const [state, setState] = useState<TtsState>('idle')
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([])
  const [voiceURI, setVoiceURI] = useState<string>('')
  const [rate, setRate] = useState(1)

  useEffect(() => {
    if (!supported) return
    const load = () => {
      const v = window.speechSynthesis.getVoices().filter(v => v.lang.toLowerCase().startsWith('en'))
      setVoices(v)
      setVoiceURI(cur => cur || (v.find(x => x.lang === 'en-IN') ?? v.find(x => x.default) ?? v[0])?.voiceURI || '')
    }
    load()
    window.speechSynthesis.addEventListener('voiceschanged', load)
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', load)
      window.speechSynthesis.cancel()
    }
  }, [supported])

  const speak = useCallback((text: string) => {
    if (!supported || !text.trim()) return
    window.speechSynthesis.cancel()
    const u = new SpeechSynthesisUtterance(text)
    const v = voices.find(x => x.voiceURI === voiceURI)
    if (v) u.voice = v
    u.lang = v?.lang ?? 'en-IN'
    u.rate = rate
    u.onstart = () => setState('speaking')
    u.onend = () => setState('idle')
    u.onerror = () => setState('idle')
    window.speechSynthesis.speak(u)
  }, [supported, voices, voiceURI, rate])

  const pause = useCallback(() => { window.speechSynthesis.pause(); setState('paused') }, [])
  const resume = useCallback(() => { window.speechSynthesis.resume(); setState('speaking') }, [])
  const stop = useCallback(() => { window.speechSynthesis.cancel(); setState('idle') }, [])

  return { supported, state, speak, pause, resume, stop, voices, voiceURI, setVoiceURI, rate, setRate }
}

/* ------------------------------------------------------------ speech-to-text */
export type SttState = 'idle' | 'listening' | 'error' | 'unsupported'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyRecognition = any

export function useSpeechRecognition(onFinal: (text: string) => void) {
  const Ctor: AnyRecognition =
    typeof window !== 'undefined' ? (window as AnyRecognition).SpeechRecognition ?? (window as AnyRecognition).webkitSpeechRecognition : undefined
  const supported = Boolean(Ctor)
  const [state, setState] = useState<SttState>(supported ? 'idle' : 'unsupported')
  const [interim, setInterim] = useState('')
  const [error, setError] = useState<string | null>(null)
  const recRef = useRef<AnyRecognition>(null)
  const onFinalRef = useRef(onFinal)
  onFinalRef.current = onFinal
  // live mode: browsers end recognition after a silence or about a minute; restart it until stop() is called
  const keepAlive = useRef(false)

  const stop = useCallback(() => {
    keepAlive.current = false
    recRef.current?.stop()
  }, [])

  const start = useCallback((lang = 'en-IN', live = false) => {
    if (!supported) return
    keepAlive.current = live
    setError(null)
    const begin = () => {
      const rec = new Ctor()
      rec.lang = lang
      rec.interimResults = true
      rec.continuous = true
      rec.onresult = (ev: AnyRecognition) => {
        let partial = ''
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const r = ev.results[i]
          if (r.isFinal) onFinalRef.current(r[0].transcript.trim())
          else partial += r[0].transcript
        }
        setInterim(partial)
      }
      rec.onerror = (ev: AnyRecognition) => {
        // silence is normal in live mode: just keep listening
        if (keepAlive.current && (ev.error === 'no-speech' || ev.error === 'aborted')) return
        const map: Record<string, string> = {
          'not-allowed': 'Microphone permission was denied.',
          'no-speech': 'No speech detected. Try again.',
          'network': 'Speech recognition needs a network connection in this browser.',
          'audio-capture': 'No microphone found.',
        }
        keepAlive.current = false
        setError(map[ev.error] ?? `Speech recognition error: ${ev.error}`)
        setState('error')
      }
      rec.onend = () => {
        setInterim('')
        if (keepAlive.current && recRef.current === rec) {
          try { begin(); return } catch { keepAlive.current = false }
        }
        setState(s => (s === 'error' ? s : 'idle'))
      }
      recRef.current = rec
      rec.start()
      setState('listening')
    }
    begin()
  }, [Ctor, supported])

  useEffect(() => () => { keepAlive.current = false; recRef.current?.abort?.() }, [])

  return { supported, state, interim, error, start, stop }
}
