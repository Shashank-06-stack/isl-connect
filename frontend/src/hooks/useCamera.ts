import { useCallback, useEffect, useRef, useState } from 'react'

export type CameraStatus = 'off' | 'requesting' | 'on' | 'denied' | 'error' | 'unsupported'

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [status, setStatus] = useState<CameraStatus>(
    typeof navigator !== 'undefined' && typeof navigator.mediaDevices?.getUserMedia === 'function' ? 'off' : 'unsupported',
  )
  const [error, setError] = useState<string | null>(null)

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach(t => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setStatus(s => (s === 'unsupported' ? s : 'off'))
  }, [])

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus('unsupported')
      setError('This browser does not support camera access. Try Chrome, Edge or Firefox over http://localhost.')
      return
    }
    setStatus('requesting')
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user', frameRate: { ideal: 30 } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play().catch(() => undefined)
      }
      setStatus('on')
    } catch (e) {
      const err = e as DOMException
      if (err.name === 'NotAllowedError' || err.name === 'SecurityError') {
        setStatus('denied')
        setError('Camera permission was denied. Allow camera access in the browser address bar and try again.')
      } else if (err.name === 'NotFoundError') {
        setStatus('error')
        setError('No camera was found on this device.')
      } else if (err.name === 'NotReadableError') {
        setStatus('error')
        setError('The camera is in use by another application.')
      } else {
        setStatus('error')
        setError(err.message || 'Could not start the camera.')
      }
    }
  }, [])

  useEffect(() => () => stop(), [stop])

  return { videoRef, status, error, start, stop }
}
