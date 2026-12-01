import { useCallback, useEffect, useRef, useState } from 'react'
import { wsUrl } from '../lib/api'
import type { EngineConfig, FrameMessage } from '../lib/types'

export type StreamStatus = 'idle' | 'connecting' | 'ready' | 'error' | 'closed'

interface Options {
  videoRef: React.RefObject<HTMLVideoElement>
  active: boolean
  mode: 'recognize' | 'collect'
  includeRaw?: boolean
  targetFps?: number
  onFrame?: (msg: FrameMessage) => void
}

/**
 * Streams webcam frames (JPEG) to the backend over WebSocket and receives landmarks + recognition
 * results. Flow-controlled: at most MAX_INFLIGHT frames are waiting for an answer at once. Keeping a few
 * frames in flight hides network latency (phones on mobile data through the public link): with one frame at
 * a time a 400 ms round trip limits the camera to ~2.5 fps.
 */
const MAX_INFLIGHT = 3

export function useLandmarkStream({ videoRef, active, mode, includeRaw = false, targetFps = 15, onFrame }: Options) {
  const [status, setStatus] = useState<StreamStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const [fps, setFps] = useState(0)
  const [latency, setLatency] = useState(0)
  const [engine, setEngine] = useState<EngineConfig | null>(null)
  const [effectiveMode, setEffectiveMode] = useState<string | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const onFrameRef = useRef(onFrame)
  onFrameRef.current = onFrame
  const cfgRef = useRef({ mode, includeRaw })
  cfgRef.current = { mode, includeRaw }

  const send = useCallback((obj: unknown) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj))
  }, [])

  useEffect(() => {
    send({ type: 'config', mode, include_raw: includeRaw })
  }, [mode, includeRaw, send])

  useEffect(() => {
    if (!active) {
      setStatus('idle')
      setFps(0)
      return
    }
    let cancelled = false
    let inflight = 0
    let timer: number | undefined
    let retry: number | undefined
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')!
    const stamps: number[] = []
    const interval = 1000 / targetFps

    const pump = () => {
      if (cancelled) return
      const ws = wsRef.current
      const video = videoRef.current
      const t0 = performance.now()
      if (ws && ws.readyState === WebSocket.OPEN && inflight < MAX_INFLIGHT && video && video.readyState >= 2 && video.videoWidth) {
        const scale = Math.min(1, 480 / video.videoWidth)
        canvas.width = Math.round(video.videoWidth * scale)
        canvas.height = Math.round(video.videoHeight * scale)
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
        inflight++
        canvas.toBlob(b => {
          if (b && ws.readyState === WebSocket.OPEN) ws.send(b)
          else inflight = Math.max(0, inflight - 1)
        }, 'image/jpeg', 0.72)
      }
      timer = window.setTimeout(pump, Math.max(5, interval - (performance.now() - t0)))
    }

    const connect = () => {
      if (cancelled) return
      setStatus('connecting')
      const ws = new WebSocket(wsUrl('/ws/stream'))
      ws.binaryType = 'arraybuffer'
      wsRef.current = ws
      ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'config', mode: cfgRef.current.mode, include_raw: cfgRef.current.includeRaw }))
      }
      ws.onmessage = ev => {
        let msg: any
        try { msg = JSON.parse(ev.data) } catch { return }
        if (msg.type === 'ready') {
          setStatus('ready')
          setError(null)
          setEngine(msg.engine)
          setEffectiveMode(msg.effective_mode)
        } else if (msg.type === 'config') {
          setEngine(msg.engine)
          setEffectiveMode(msg.effective_mode)
        } else if (msg.type === 'error') {
          setError(msg.message)
          inflight = Math.max(0, inflight - 1)
        } else if (msg.type === 'frame') {
          inflight = Math.max(0, inflight - 1)
          const now = performance.now()
          stamps.push(now)
          while (stamps.length && now - stamps[0] > 1000) stamps.shift()
          setFps(stamps.length)
          setLatency(msg.latency_ms)
          if (msg.mode !== undefined) setEffectiveMode(msg.mode)
          onFrameRef.current?.(msg as FrameMessage)
        }
      }
      ws.onerror = () => setError('Lost connection to the recognition server.')
      ws.onclose = () => {
        inflight = 0
        if (cancelled) return
        setStatus('error')
        retry = window.setTimeout(connect, 1500)
      }
    }

    connect()
    pump()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
      window.clearTimeout(retry)
      wsRef.current?.close()
      wsRef.current = null
      setStatus('closed')
    }
  }, [active, targetFps, videoRef])

  const updateEngine = useCallback((cfg: Partial<EngineConfig>) => send({ type: 'config', engine: cfg }), [send])
  const reset = useCallback(() => send({ type: 'reset' }), [send])

  return { status, error, fps, latency, engine, effectiveMode, updateEngine, reset }
}
