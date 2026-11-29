import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { HAND_EDGES, neutralFrame, type Framing } from '../lib/draw'
import type { Point, SkeletalFrame } from '../lib/types'

/**
 * 3-D mannequin signer driven by MediaPipe-topology landmark frames (isl-skeletal-v1).
 *
 * Coordinates: x,y are normalised image coordinates (y down); pose z is depth relative to the hips
 * (same scale as x, negative = towards the camera); hand z is relative to the wrist.
 * World space: shoulder width = 1 unit, +Y up, +Z towards the viewer.
 */

const Z_SCALE = 0.6 // MediaPipe depth is noisy; damp it
const COLORS = { skin: 0xe2ab86, skinDark: 0xc98f6b, shirt: 0x4f46e5, shirtDark: 0x4338ca, hair: 0x2b2118, eye: 0x1f2937 }

interface Props {
  frame: SkeletalFrame
  framing: Framing
  nonmanual?: string | null
  dim?: boolean
}

type Rig = ReturnType<typeof buildRig>

const UP = new THREE.Vector3(0, 1, 0)
const tmpDir = new THREE.Vector3()

function limb(radius: number, mat: THREE.Material) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 1, 14, 1, true), mat)
  m.castShadow = true
  return m
}
function joint(radius: number, mat: THREE.Material) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 12), mat)
  m.castShadow = true
  return m
}
function placeLimb(m: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) {
  tmpDir.subVectors(b, a)
  const len = tmpDir.length()
  m.visible = len > 1e-4
  if (!m.visible) return
  m.position.copy(a).addScaledVector(tmpDir, 0.5)
  m.quaternion.setFromUnitVectors(UP, tmpDir.normalize())
  m.scale.set(1, len, 1)
}

function buildHand(mats: { skin: THREE.Material; skinDark: THREE.Material }) {
  const group = new THREE.Group()
  const bones = HAND_EDGES.filter(([a, b]) => !(a === 0 && b === 17) && !(a === 5 && b === 9) && !(a === 9 && b === 13) && !(a === 13 && b === 17))
    .map(e => ({ e, m: limb(0.028, mats.skin) }))
  const joints = Array.from({ length: 21 }, (_, i) => joint(i === 0 ? 0.05 : [4, 8, 12, 16, 20].includes(i) ? 0.03 : 0.032, mats.skin))
  const palmGeo = new THREE.BufferGeometry()
  palmGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6 * 3), 3))
  palmGeo.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5])
  const palm = new THREE.Mesh(palmGeo, new THREE.MeshStandardMaterial({ color: COLORS.skin, side: THREE.DoubleSide, roughness: 0.7 }))
  const fist = joint(0.1, mats.skin)
  bones.forEach(b => group.add(b.m))
  joints.forEach(j => group.add(j))
  group.add(palm, fist)
  return { group, bones, joints, palm, fist }
}

function buildRig(scene: THREE.Scene) {
  const mats = {
    skin: new THREE.MeshStandardMaterial({ color: COLORS.skin, roughness: 0.65 }),
    skinDark: new THREE.MeshStandardMaterial({ color: COLORS.skinDark, roughness: 0.7 }),
    shirt: new THREE.MeshStandardMaterial({ color: COLORS.shirt, roughness: 0.8 }),
    shirtDark: new THREE.MeshStandardMaterial({ color: COLORS.shirtDark, roughness: 0.8 }),
    hair: new THREE.MeshStandardMaterial({ color: COLORS.hair, roughness: 0.9 }),
    eye: new THREE.MeshStandardMaterial({ color: COLORS.eye, roughness: 0.3 }),
  }
  const root = new THREE.Group()
  scene.add(root)

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.5, 1, 8, 20), mats.shirt)
  torso.castShadow = true
  const neck = limb(0.15, mats.skinDark)
  // shoulder yoke: the slope from the shoulders up to the neck (trapezius), so the neck does not look long
  const yoke = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 16), mats.shirt)
  yoke.castShadow = true
  const head = new THREE.Group()
  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.3, 32, 24), mats.skin)
  skull.scale.set(0.86, 1.05, 0.95)
  skull.position.y = -0.04
  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.31, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.45), mats.hair)
  hair.scale.set(0.88, 1.05, 0.97)
  hair.position.y = -0.02
  const eyes = [-1, 1].map(s => { const e = joint(0.028, mats.eye); e.position.set(s * 0.095, -0.01, 0.26); return e })
  const brows = [-1, 1].map(s => {
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.018, 0.02), mats.hair)
    b.position.set(s * 0.095, 0.06, 0.265)
    return b
  })
  const mouth = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.01, 6, 16, Math.PI), new THREE.MeshStandardMaterial({ color: 0x9a4b3c }))
  mouth.rotation.z = Math.PI
  mouth.position.set(0, -0.15, 0.25)
  head.add(skull, hair, ...eyes, ...brows, mouth)

  const upper = [limb(0.1, mats.shirtDark), limb(0.1, mats.shirtDark)]
  const fore = [limb(0.075, mats.skinDark), limb(0.075, mats.skinDark)]
  const shoulders = [joint(0.11, mats.shirtDark), joint(0.11, mats.shirtDark)]
  const elbows = [joint(0.09, mats.shirtDark), joint(0.08, mats.skinDark)]
  const hands = [buildHand(mats), buildHand(mats)]
  root.add(torso, yoke, neck, head, ...upper, ...fore, ...shoulders, ...elbows, hands[0].group, hands[1].group)
  return { root, torso, yoke, neck, head, brows, upper, fore, shoulders, elbows, hands, mats }
}

function updateRig(rig: Rig, frame: SkeletalFrame, framing: Framing, nonmanual: string | null | undefined, dim: boolean) {
  const S = 1 / Math.max(framing.sw, 1e-3)
  const pose = frame.pose ?? neutralFrame().pose!
  const P = (p: Point, zOff = 0) => new THREE.Vector3((p[0] - framing.cx) * S, -(p[1] - framing.cy) * S, -((p[2] ?? 0) + zOff) * S * Z_SCALE)
  const vis = (i: number) => (pose[i]?.[3] ?? 1) > 0.25
  const pz = (i: number) => (vis(i) ? pose[i][2] ?? 0 : 0)
  const poseP = (i: number) => { const p = pose[i]; return P([p[0], p[1], pz(i)]) }

  const ls = poseP(11), rs = poseP(12)
  const sw = ls.distanceTo(rs) || 1
  const down = new THREE.Vector3(0, -1, 0)
  const lh = vis(23) ? poseP(23) : ls.clone().addScaledVector(down, sw * 1.45)
  const rh = vis(24) ? poseP(24) : rs.clone().addScaledVector(down, sw * 1.45)

  // torso: capsule spanning shoulders -> hips, oriented by the shoulder line
  const sMid = ls.clone().add(rs).multiplyScalar(0.5)
  const hMid = lh.clone().add(rh).multiplyScalar(0.5)
  const axis = sMid.clone().sub(hMid)
  const height = Math.max(axis.length(), 0.5)
  rig.torso.position.copy(hMid).addScaledVector(axis, 0.5).addScaledVector(axis.clone().normalize(), -0.05)
  const across = rs.clone().sub(ls).normalize()
  const yAxis = axis.clone().normalize()
  const zAxis = new THREE.Vector3().crossVectors(across, yAxis).normalize()
  const xAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize()
  rig.torso.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis))
  rig.torso.scale.set(sw * 0.9, height * 0.56, sw * 0.45) // capsule(0.5, 1) is 1 wide, 2 tall

  // head
  const earsOk = vis(7) && vis(8)
  const headC = earsOk ? poseP(7).add(poseP(8)).multiplyScalar(0.5) : poseP(0).add(new THREE.Vector3(0, 0.05, -0.1))
  const headScale = Math.max(sw * 1.05, earsOk ? poseP(7).distanceTo(poseP(8)) * 1.7 : 0)
  rig.head.position.copy(headC)
  rig.head.scale.setScalar(headScale)
  // ear 7 = signer's left = +x in world; roll is the tilt of the 8 -> 7 vector
  let roll = earsOk ? Math.atan2(poseP(7).y - poseP(8).y, poseP(7).x - poseP(8).x) : 0
  if (Math.abs(roll) > Math.PI / 2) roll = 0 // implausible (swapped/noisy ears): keep upright
  const nose = poseP(0)
  const yaw = earsOk ? Math.atan2(nose.x - headC.x, 0.25 * headScale) * 0.6 : 0
  rig.head.rotation.set(0, yaw, roll)
  // yoke sits on the shoulder line, rises a little towards the neck, and follows the torso orientation
  rig.yoke.position.copy(sMid).addScaledVector(yAxis, -sw * 0.03)
  rig.yoke.quaternion.copy(rig.torso.quaternion)
  rig.yoke.scale.set(sw * 0.98, sw * 0.4, sw * 0.44)
  // neck: from inside the yoke to just under the jaw
  const neckTop = headC.clone().addScaledVector(yAxis, -0.2 * headScale)
  const neckBase = sMid.clone().addScaledVector(yAxis, sw * 0.06)
  placeLimb(rig.neck, neckBase, neckTop.y > neckBase.y ? neckTop : neckBase.clone().addScaledVector(yAxis, sw * 0.05))

  // non-manual markers
  const nm = (nonmanual ?? '').toLowerCase()
  const lift = nm.includes('raised') ? 0.035 : 0
  const furrow = nm.includes('furrow') ? 0.35 : 0
  rig.brows.forEach((b, k) => { b.position.y = 0.06 + lift; b.rotation.z = (k === 0 ? -1 : 1) * furrow })

  // arms + hands. index 0 = signer's left (pose 11/13/15, left_hand), 1 = right
  const sides = [
    { s: 11, e: 13, w: 15, hand: frame.left_hand },
    { s: 12, e: 14, w: 16, hand: frame.right_hand },
  ]
  sides.forEach((side, k) => {
    const sP = poseP(side.s), eP = poseP(side.e)
    const H = rig.hands[k]
    let wrist: THREE.Vector3
    if (side.hand) {
      const wz = pz(side.w)
      const pts = side.hand.map(p => P([p[0], p[1], (p[2] ?? 0)], wz))
      wrist = pts[0]
      H.bones.forEach(({ e: [a, b], m }) => { m.visible = true; placeLimb(m, pts[a], pts[b]) })
      H.joints.forEach((j, i) => { j.visible = true; j.position.copy(pts[i]) })
      const pos = H.palm.geometry.getAttribute('position') as THREE.BufferAttribute
      ;[0, 1, 5, 9, 13, 17].forEach((idx, i) => pos.setXYZ(i, pts[idx].x, pts[idx].y, pts[idx].z))
      pos.needsUpdate = true
      H.palm.geometry.computeVertexNormals()
      H.palm.visible = true
      H.fist.visible = false
    } else {
      wrist = poseP(side.w)
      H.bones.forEach(b => (b.m.visible = false))
      H.joints.forEach(j => (j.visible = false))
      H.palm.visible = false
      H.fist.visible = true
      H.fist.position.copy(wrist)
    }
    placeLimb(rig.upper[k], sP, eP)
    placeLimb(rig.fore[k], eP, wrist)
    rig.shoulders[k].position.copy(sP)
    rig.elbows[k].position.copy(eP)
  })

  const opacity = dim ? 0.3 : 1
  Object.values(rig.mats).forEach(m => { m.transparent = dim; m.opacity = opacity })
}

export default function Avatar3D({ frame, framing, nonmanual, dim = false }: Props) {
  const mountRef = useRef<HTMLDivElement>(null)
  const state = useRef<{ renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.PerspectiveCamera; rig: Rig; render: () => void } | null>(null)

  useEffect(() => {
    const mount = mountRef.current!
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    } catch {
      mount.textContent = 'WebGL is not available in this browser, so use the 2D view.'
      return
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.PCFSoftShadowMap
    mount.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(35, 4 / 3, 0.1, 100)
    camera.position.set(0, 0.1, 6.2)
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8890a8, 1.6))
    const key = new THREE.DirectionalLight(0xffffff, 2.2)
    key.position.set(2.5, 4, 5)
    key.castShadow = true
    key.shadow.mapSize.set(1024, 1024)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0xa5b4fc, 1.2)
    rim.position.set(-3, 2, -3)
    scene.add(rim)
    const floor = new THREE.Mesh(new THREE.CircleGeometry(2.4, 48), new THREE.ShadowMaterial({ opacity: 0.18 }))
    floor.rotation.x = -Math.PI / 2
    floor.position.y = -2.3
    floor.receiveShadow = true
    scene.add(floor)

    const rig = buildRig(scene)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.target.set(0, 0.1, 0)
    controls.enablePan = false
    controls.minDistance = 3
    controls.maxDistance = 10
    controls.enableDamping = true

    const render = () => renderer.render(scene, camera)
    let raf = 0
    const loop = () => { if (controls.update()) render(); raf = requestAnimationFrame(loop) }
    controls.addEventListener('change', render)
    raf = requestAnimationFrame(loop)

    const resize = () => {
      const { width, height } = mount.getBoundingClientRect()
      if (!width || !height) return
      renderer.setSize(width, height, false)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      render()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(mount)
    state.current = { renderer, scene, camera, rig, render }
    resize()

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      controls.dispose()
      scene.traverse(o => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose()
          const m = o.material as THREE.Material | THREE.Material[]
          ;(Array.isArray(m) ? m : [m]).forEach(x => x.dispose())
        }
      })
      renderer.dispose()
      renderer.domElement.remove()
      state.current = null
    }
  }, [])

  useEffect(() => {
    const s = state.current
    if (!s) return
    updateRig(s.rig, frame, framing, nonmanual, dim)
    s.render()
  })

  return <div ref={mountRef} className="avatar-3d" aria-label="3D signing avatar (drag to rotate)" role="img" />
}
