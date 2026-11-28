import { CameraOff, Loader2 } from 'lucide-react'
import { useEffect, useRef, type ReactNode } from 'react'
import { drawOverlay } from '../lib/draw'
import type { OverlayLandmarks } from '../lib/types'
import type { CameraStatus } from '../hooks/useCamera'

interface Props {
  videoRef: React.RefObject<HTMLVideoElement>
  status: CameraStatus
  landmarks: OverlayLandmarks | null
  showOverlay?: boolean
  children?: ReactNode
  badge?: ReactNode
}

/** Mirrored webcam preview with the landmark overlay drawn in the same (mirrored) space. */
export default function CameraView({ videoRef, status, landmarks, showOverlay = true, children, badge }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const c = canvasRef.current
    if (!c) return
    const { width, height } = c.getBoundingClientRect()
    const dpr = window.devicePixelRatio || 1
    if (c.width !== Math.round(width * dpr)) {
      c.width = Math.round(width * dpr)
      c.height = Math.round(height * dpr)
    }
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    drawOverlay(ctx, showOverlay && status === 'on' ? landmarks : null, width, height)
  }, [landmarks, showOverlay, status])

  return (
    <div className={`camera ${status === 'on' ? 'camera-on' : ''}`}>
      <video ref={videoRef} className="camera-video" playsInline muted />
      <canvas ref={canvasRef} className="camera-overlay" />
      {status !== 'on' && (
        <div className="camera-placeholder">
          {status === 'requesting' ? <Loader2 className="spin" size={34} /> : <CameraOff size={34} />}
          <p>{status === 'requesting' ? 'Waiting for camera permission…' : 'Camera is off'}</p>
        </div>
      )}
      {badge && <div className="camera-badge">{badge}</div>}
      {children}
    </div>
  )
}
