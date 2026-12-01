import { useEffect, useRef } from 'react'
import { drawAvatar, type Framing } from '../lib/draw'
import type { SkeletalFrame } from '../lib/types'

interface Props {
  frame: SkeletalFrame
  framing: Framing
  nonmanual?: string | null
  dim?: boolean
  className?: string
  focusHands?: boolean
}

export default function AvatarCanvas({ frame, framing, nonmanual, dim, className, focusHands }: Props) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const c = ref.current
    if (!c) return
    const dpr = window.devicePixelRatio || 1
    const { width, height } = c.getBoundingClientRect()
    if (!width || !height) return
    if (c.width !== Math.round(width * dpr) || c.height !== Math.round(height * dpr)) {
      c.width = Math.round(width * dpr)
      c.height = Math.round(height * dpr)
    }
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    drawAvatar(ctx, frame, width, height, framing, { nonmanual, dim, focusHands })
  })

  return <canvas ref={ref} className={className ?? 'avatar-canvas'} aria-label="Signing avatar" role="img" />
}
