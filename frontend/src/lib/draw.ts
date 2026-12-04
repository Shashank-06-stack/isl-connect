import type { OverlayLandmarks, Point, SkeletalAnimation, SkeletalFrame } from './types'

export const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
]
const POSE_EDGES: [number, number][] = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]]

/* -------------------------------------------------------------- webcam overlay */
export function drawOverlay(ctx: CanvasRenderingContext2D, lm: OverlayLandmarks | null, w: number, h: number) {
  ctx.clearRect(0, 0, w, h)
  if (!lm) return
  const P = (p: Point) => [p[0] * w, p[1] * h] as const
  ctx.lineCap = 'round'
  if (lm.pose) {
    ctx.strokeStyle = 'rgba(255,255,255,0.55)'
    ctx.lineWidth = 2.5
    for (const [a, b] of POSE_EDGES) {
      const pa = lm.pose[a], pb = lm.pose[b]
      if ((pa[2] ?? 1) < 0.4 || (pb[2] ?? 1) < 0.4) continue
      ctx.beginPath(); ctx.moveTo(...P(pa)); ctx.lineTo(...P(pb)); ctx.stroke()
    }
  }
  const hand = (pts: Point[] | null, color: string) => {
    if (!pts) return
    ctx.strokeStyle = color
    ctx.lineWidth = 2.5
    for (const [a, b] of HAND_EDGES) {
      ctx.beginPath(); ctx.moveTo(...P(pts[a])); ctx.lineTo(...P(pts[b])); ctx.stroke()
    }
    ctx.fillStyle = '#fff'
    for (const p of pts) {
      ctx.beginPath(); ctx.arc(...P(p), 2.6, 0, Math.PI * 2); ctx.fill()
    }
  }
  hand(lm.left_hand, '#22d3ee')
  hand(lm.right_hand, '#a78bfa')
}

/* -------------------------------------------------------------- neutral pose */
export function neutralFrame(): SkeletalFrame {
  const pose: Point[] = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 0])
  const set: Record<number, [number, number]> = {
    0: [0.5, 0.355], 2: [0.522, 0.335], 5: [0.478, 0.335], 7: [0.545, 0.345], 8: [0.455, 0.345], 9: [0.51, 0.385],
    // MediaPipe convention: odd indices = signer's LEFT = image right (larger x)
    10: [0.49, 0.385], 11: [0.6, 0.46], 12: [0.4, 0.46], 13: [0.63, 0.64], 14: [0.37, 0.64], 15: [0.615, 0.8],
    16: [0.385, 0.8], 23: [0.57, 0.88], 24: [0.43, 0.88],
  }
  for (const [i, [x, y]] of Object.entries(set)) pose[+i] = [x, y, 0, 0.99]
  return { pose, left_hand: null, right_hand: null }
}

/* -------------------------------------------------------------- interpolation */
function lerpPts(a: Point[] | null, b: Point[] | null, u: number): Point[] | null {
  if (!a) return u > 0.5 ? b : null
  if (!b) return u < 0.5 ? a : null
  return a.map((p, i) => p.map((v, k) => v + ((b[i]?.[k] ?? v) - v) * u))
}

export function frameTimes(anim: SkeletalAnimation): number[] {
  const fps = anim.fps || 15
  return anim.frames.map((f, i) => (typeof f.t === 'number' ? f.t : i / fps))
}

export function animDuration(anim: SkeletalAnimation): number {
  const t = frameTimes(anim)
  return (t[t.length - 1] ?? 0) + 1 / (anim.fps || 15)
}

export function sampleAnimation(anim: SkeletalAnimation, times: number[], t: number): SkeletalFrame {
  const f = anim.frames
  if (!f.length) return neutralFrame()
  if (t <= times[0]) return f[0]
  if (t >= times[times.length - 1]) return f[f.length - 1]
  let i = 0
  while (i < times.length - 2 && times[i + 1] < t) i++
  const u = (t - times[i]) / Math.max(1e-6, times[i + 1] - times[i])
  return {
    pose: lerpPts(f[i].pose, f[i + 1].pose, u),
    left_hand: lerpPts(f[i].left_hand, f[i + 1].left_hand, u),
    right_hand: lerpPts(f[i].right_hand, f[i + 1].right_hand, u),
  }
}

/* -------------------------------------------------------------- proportions */
const COMMON_ASPECTS = [9 / 16, 3 / 4, 1, 4 / 3, 16 / 9]

/** Estimate image height/width from the body: nose-to-shoulder height is about 0.59 shoulder widths. */
export function estimateAspect(anim: SkeletalAnimation): number {
  const r: number[] = []
  for (const f of anim.frames) {
    const p = f.pose
    if (!p || (p[0][3] ?? 1) < 0.5 || (p[11][3] ?? 1) < 0.5 || (p[12][3] ?? 1) < 0.5) continue
    const sw = Math.abs(p[11][0] - p[12][0])
    const vy = (p[11][1] + p[12][1]) / 2 - p[0][1]
    if (sw > 1e-3 && vy > 0) r.push(vy / sw)
  }
  if (r.length < 2) return 1
  r.sort((a, b) => a - b)
  const est = 0.59 / r[r.length >> 1]
  return COMMON_ASPECTS.reduce((best, a) => (Math.abs(Math.log(a / est)) < Math.abs(Math.log(best / est)) ? a : best), 1)
}

/**
 * Landmarks are normalised by image width (x) and height (y), so a recording from a 16:9 video looks
 * vertically stretched (long neck, tall body) if drawn as-is. Return a copy with y multiplied by the
 * recording's aspect (height / width) so the avatar has true body proportions.
 */
export function trueProportions(anim: SkeletalAnimation): SkeletalAnimation {
  const a = anim.aspect ?? estimateAspect(anim)
  if (Math.abs(a - 1) < 1e-3) return { ...anim, aspect: 1 }
  const fix = (pts: Point[] | null | undefined) => (pts ? pts.map(p => { const q = [...p] as Point; q[1] = p[1] * a; return q }) : pts ?? null)
  return { ...anim, aspect: 1, frames: anim.frames.map(f => ({ ...f, pose: fix(f.pose), left_hand: fix(f.left_hand), right_hand: fix(f.right_hand) })) }
}

/* -------------------------------------------------------------- framing */
export interface Framing { cx: number; cy: number; sw: number }

/** Median shoulder centre/width over the animation so every sign is drawn at the same size and place. */
export function computeFraming(anim: SkeletalAnimation | null): Framing {
  const cxs: number[] = [], cys: number[] = [], sws: number[] = []
  for (const f of anim?.frames ?? []) {
    const p = f.pose
    if (!p || (p[11][3] ?? 1) < 0.3 || (p[12][3] ?? 1) < 0.3) continue
    cxs.push((p[11][0] + p[12][0]) / 2)
    cys.push((p[11][1] + p[12][1]) / 2)
    sws.push(Math.hypot(p[11][0] - p[12][0], p[11][1] - p[12][1]))
  }
  const med = (a: number[], d: number) => (a.length ? a.sort((x, y) => x - y)[a.length >> 1] : d)
  return { cx: med(cxs, 0.5), cy: med(cys, 0.46), sw: med(sws, 0.2) }
}

/**
 * Smooth hand-over between two signs: `a` (drawn with framing fa) eases into `b` (framing fb). Every sign is
 * recorded at its own place and size in the image, so `a` is first moved into b's framing; the result is in
 * b's coordinates and is drawn with fb.
 */
export function blendFrames(a: SkeletalFrame, fa: Framing, b: SkeletalFrame, fb: Framing, u: number): SkeletalFrame {
  const k = fb.sw / Math.max(fa.sw, 1e-6)
  const move = (pts: Point[] | null) => pts && pts.map(p => {
    const q = [...p]
    q[0] = (p[0] - fa.cx) * k + fb.cx
    q[1] = (p[1] - fa.cy) * k + fb.cy
    if (q.length > 2) q[2] = (p[2] ?? 0) * k
    return q
  })
  const s = Math.min(1, Math.max(0, u))
  const e = s * s * (3 - 2 * s) // ease in and out
  return {
    pose: lerpPts(move(a.pose), b.pose, e),
    left_hand: lerpPts(move(a.left_hand), b.left_hand, e),
    right_hand: lerpPts(move(a.right_hand), b.right_hand, e),
  }
}

/* -------------------------------------------------------------- avatar */
export interface AvatarTheme { skin: string; skinShade: string; shirt: string; shirtShade: string; hair: string; bg: string; line: string }
export const DEFAULT_THEME: AvatarTheme = {
  skin: '#e8b48f', skinShade: '#c98f6b', shirt: '#4f46e5', shirtShade: '#4338ca', hair: '#2b2118', bg: 'transparent', line: '#1f2937',
}

export function drawAvatar(ctx: CanvasRenderingContext2D, frame: SkeletalFrame, w: number, h: number,
  framing: Framing, opts: { theme?: AvatarTheme; nonmanual?: string | null; dim?: boolean; focusHands?: boolean } = {}) {
  const th = opts.theme ?? DEFAULT_THEME
  ctx.clearRect(0, 0, w, h)
  let S = (w * 0.24) / framing.sw // shoulder width -> 24% of the canvas width
  let ox = w / 2, oy = h * 0.42, cx = framing.cx, cy = framing.cy
  // fingerspelling: zoom in on the hands so the hand shape is readable
  if (opts.focusHands) {
    // one steady close-up of chest + hands for every letter (no jumping), face still in view
    cy = framing.cy + 0.45 * framing.sw
    S *= 1.18
    oy = h * 0.5
  }
  const tx = (x: number) => ox + (x - cx) * S
  const ty = (y: number) => oy + (y - cy) * S
  const pose = frame.pose ?? neutralFrame().pose!
  const P = (i: number) => [tx(pose[i][0]), ty(pose[i][1])] as [number, number]
  const vis = (i: number) => (pose[i]?.[3] ?? 1) > 0.25
  const sw = Math.hypot(P(11)[0] - P(12)[0], P(11)[1] - P(12)[1])

  ctx.save()
  if (opts.dim) ctx.globalAlpha = 0.35
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  // torso
  const ls = P(11), rs = P(12)
  const lh = vis(23) ? P(23) : [ls[0] - sw * 0.08, ls[1] + sw * 1.45]
  const rh = vis(24) ? P(24) : [rs[0] + sw * 0.08, rs[1] + sw * 1.45]
  const bottom = Math.max(lh[1], rh[1], ls[1] + sw * 1.2)
  ctx.fillStyle = th.shirt
  ctx.beginPath()
  ctx.moveTo(ls[0] + sw * 0.06, ls[1] - sw * 0.04)
  ctx.quadraticCurveTo((ls[0] + rs[0]) / 2, ls[1] - sw * 0.12, rs[0] - sw * 0.06, rs[1] - sw * 0.04)
  ctx.lineTo(rh[0] - sw * 0.02, bottom + sw)
  ctx.lineTo(lh[0] + sw * 0.02, bottom + sw)
  ctx.closePath()
  ctx.fill()

  // neck + head
  const mid: [number, number] = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2]
  const nose = P(0)
  const ear = vis(7) && vis(8) ? [P(7), P(8)] : null
  const headR = Math.max(sw * 0.34, ear ? Math.hypot(ear[0][0] - ear[1][0], ear[0][1] - ear[1][1]) * 0.62 : 0)
  const headC: [number, number] = ear ? [(ear[0][0] + ear[1][0]) / 2, (ear[0][1] + ear[1][1]) / 2 + headR * 0.05] : [nose[0], nose[1] - headR * 0.1]
  ctx.strokeStyle = th.skinShade
  ctx.lineWidth = sw * 0.2
  ctx.beginPath(); ctx.moveTo(mid[0], mid[1] - sw * 0.05); ctx.lineTo(headC[0], headC[1] + headR * 0.7); ctx.stroke()
  ctx.fillStyle = th.skin
  ctx.beginPath(); ctx.ellipse(headC[0], headC[1], headR * 0.86, headR, 0, 0, Math.PI * 2); ctx.fill()
  ctx.fillStyle = th.hair
  ctx.beginPath(); ctx.ellipse(headC[0], headC[1] - headR * 0.35, headR * 0.9, headR * 0.7, 0, Math.PI, Math.PI * 2); ctx.fill()

  // face: eyes, brows (non-manual markers), mouth
  const eyeY = headC[1] + headR * 0.05
  const ex = headR * 0.33
  ctx.fillStyle = th.line
  for (const s of [-1, 1]) { ctx.beginPath(); ctx.arc(headC[0] + s * ex, eyeY, headR * 0.07, 0, Math.PI * 2); ctx.fill() }
  const nm = (opts.nonmanual ?? '').toLowerCase()
  const browLift = nm.includes('raised') ? headR * 0.12 : 0
  const furrow = nm.includes('furrow') ? headR * 0.1 : 0
  ctx.strokeStyle = th.hair
  ctx.lineWidth = headR * 0.07
  for (const s of [-1, 1]) {
    ctx.beginPath()
    ctx.moveTo(headC[0] + s * (ex + headR * 0.14), eyeY - headR * 0.2 - browLift)
    ctx.lineTo(headC[0] + s * (ex - headR * 0.14), eyeY - headR * 0.2 - browLift + furrow)
    ctx.stroke()
  }
  ctx.strokeStyle = '#9a4b3c'
  ctx.lineWidth = headR * 0.06
  ctx.beginPath(); ctx.arc(headC[0], headC[1] + headR * 0.42, headR * 0.18, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke()

  // arms (draw the arm further from the camera first, using pose z)
  const arms = [
    { s: 11, e: 13, wr: 15, hand: frame.left_hand },
    { s: 12, e: 14, wr: 16, hand: frame.right_hand },
  ].sort((a, b) => (pose[b.wr][2] ?? 0) - (pose[a.wr][2] ?? 0))
  for (const arm of arms) {
    const s = P(arm.s), e = P(arm.e)
    const wr = arm.hand ? ([tx(arm.hand[0][0]), ty(arm.hand[0][1])] as [number, number]) : P(arm.wr)
    ctx.strokeStyle = th.shirtShade
    ctx.lineWidth = sw * 0.2
    ctx.beginPath(); ctx.moveTo(...s); ctx.lineTo(...e); ctx.stroke()
    ctx.strokeStyle = th.skinShade
    ctx.lineWidth = sw * 0.15
    ctx.beginPath(); ctx.moveTo(...e); ctx.lineTo(...wr); ctx.stroke()
    drawHand(ctx, arm.hand, wr, sw, tx, ty, th)
  }
  ctx.restore()
}

function drawHand(ctx: CanvasRenderingContext2D, hand: Point[] | null, wrist: [number, number], sw: number,
  tx: (x: number) => number, ty: (y: number) => number, th: AvatarTheme) {
  if (!hand) {
    ctx.fillStyle = th.skin
    ctx.beginPath(); ctx.arc(wrist[0], wrist[1] + sw * 0.03, sw * 0.085, 0, Math.PI * 2); ctx.fill()
    return
  }
  const H = hand.map(p => [tx(p[0]), ty(p[1])] as [number, number])
  const palm = [0, 1, 5, 9, 13, 17]
  ctx.fillStyle = th.skin
  ctx.strokeStyle = th.skin
  ctx.lineWidth = sw * 0.05
  ctx.beginPath()
  palm.forEach((i, k) => (k ? ctx.lineTo(...H[i]) : ctx.moveTo(...H[i])))
  ctx.closePath(); ctx.fill(); ctx.stroke()
  // fingers
  const fingers = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
  const path = (f: number[]) => {
    ctx.beginPath(); ctx.moveTo(...H[f[0]])
    for (const i of f.slice(1)) ctx.lineTo(...H[i])
  }
  const depth = (f: number[]) => f.reduce((a, i) => a + (hand[i][2] ?? 0), 0) / f.length
  fingers.map((f, k) => ({ f, k, z: depth(f) })).sort((a, b) => b.z - a.z).forEach(({ f, k }) => {
    const fw = sw * (k === 0 ? 0.062 : 0.054)
    ctx.strokeStyle = th.line
    ctx.globalAlpha *= 0.55
    ctx.lineWidth = fw + sw * 0.022
    path(f); ctx.stroke()
    ctx.globalAlpha /= 0.55
    ctx.strokeStyle = th.skin
    ctx.lineWidth = fw
    path(f); ctx.stroke()
    // knuckle creases and a fingertip nail make curled fingers readable
    ctx.fillStyle = th.skinShade
    for (const i of f.slice(1, 3)) { ctx.beginPath(); ctx.arc(H[i][0], H[i][1], fw * 0.22, 0, Math.PI * 2); ctx.fill() }
    const tip = H[f[3]]
    ctx.fillStyle = '#f6d5c3'
    ctx.beginPath(); ctx.arc(tip[0], tip[1], fw * 0.26, 0, Math.PI * 2); ctx.fill()
  })
}
