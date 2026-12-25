// 特写摄影棚：暗色背景里只有一个主角，成员D 和她的导演椅，或者导演羊（各自的尺寸和互动在 sitters.ts）。
// 左右拖转人、上下拖转镜头、滚轮从全身拉近到脸。灯固定、人转动。
// 机位固定在 3.5 米外，拉近靠收窄视角，脸不会因为透视变形。进来以后影厅停止绘制。
import * as THREE from 'three'
import { prefersReducedMotion } from '../modules/util'
import type { Space } from '../app/context'
import { fine } from '../app/env'
import { DragVelocity, coastStep } from './dragVelocity'
import { shared } from './light'
import { newRig, studioRig, type MemberD } from './memberd'
import { BACKDROP_FRAGMENT, BACKDROP_VERTEX, FLOOR_FRAGMENT, FLOOR_VERTEX } from './memberdShader'
import { MemberSitter, type Act, type Sitter, type SitterView } from './sitters'

const RAD = Math.PI / 180
/** 成员D 的模型 1 单位是 1.33 米；羊也沿用这个机位 */
const DISTANCE = 3.5 / 1.33
const UP = new THREE.Vector3(0, 1, 0)
const LOW = -12 * RAD, HIGH = 25 * RAD
/** 等特写版模型最多几秒，到点先用影厅版开灯 */
const PATIENCE = 4

export class Studio implements Space {
  readonly group = new THREE.Group()
  active = false
  onExit: (() => void) | null = null
  /** 灯亮之前提示正在准备 */
  onStateChange: ((state: 'waiting' | 'ready' | 'failed') => void) | null = null
  /** 点了主角身上能点的，或者刚进来（reset） */
  onAct: ((by: Act | 'reset') => void) | null = null
  /** 现在的主角 */
  sitter: Sitter
  readonly her: MemberSitter

  private stand = new THREE.Group()
  private turn = 0
  private speed = 0
  private goalTurn = 0
  private mode: 'idle' | 'drag' | 'coast' | 'spring' = 'idle'
  private tilt = 0
  private goalTilt = 0
  /** 0 全身，1 脸 */
  private zoom = 0
  private goalZoom = 0
  private aspect = 1
  /** 正面的灯、身后的轮廓光现在多亮 */
  private front = 0
  private rim = 0
  private waited = 0
  private state: 'waiting' | 'ready' | 'failed' = 'waiting'
  private pointer = { x: 0, y: 0, active: false }
  private dragVelocity = new DragVelocity()
  /** 上一帧以来手拖过的弧度 */
  private dragged = 0
  private target = new THREE.Vector3()
  private look = new THREE.Vector3()
  private clip = { near: 0, far: 0 }
  private toModel = { value: new THREE.Matrix4() }
  private backdrop = { uAspect: { value: 1 }, uLevel: { value: 0 } }
  private lights = newRig()
  /** 地面用的灯：方向在主角的坐标里 */
  private ground = {
    uDir: { value: this.lights.dir.map(() => new THREE.Vector3()) }, uCol: { value: this.lights.color }, uAmb: { value: this.lights.ambient },
    uToModel: this.toModel, uFloor: { value: null as THREE.Texture | null },
  }
  private floor: THREE.Mesh
  private raycaster = new THREE.Raycaster()
  /** 上一帧光标在画面里的位置 */
  private swept = new THREE.Vector2()
  private sweptRay = new THREE.Ray()
  /** 上一帧还按着拖：松手那一帧光标挪的路算拖动，不算划头发 */
  private held = false
  private ndc = new THREE.Vector2()

  constructor(private camera: THREE.PerspectiveCamera, private canvas: HTMLCanvasElement, readonly member: MemberD) {
    this.group.name = 'Studio'
    this.group.visible = false
    this.sitter = this.her = new MemberSitter(member)
    const uExp = member.uniforms.uExp
    const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: { uExp, ...this.backdrop }, vertexShader: BACKDROP_VERTEX, fragmentShader: BACKDROP_FRAGMENT, depthTest: false, depthWrite: false,
    }))
    backdrop.renderOrder = -10
    const floor = new THREE.Mesh(new THREE.CircleGeometry(1.95, 72).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
      uniforms: { uExp, ...this.ground },
      vertexShader: FLOOR_VERTEX, fragmentShader: FLOOR_FRAGMENT, depthWrite: false,
      blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
    }))
    this.floor = floor
    floor.renderOrder = -9
    backdrop.frustumCulled = floor.frustumCulled = false
    this.group.add(backdrop, floor, this.stand)
  }

  open(sitter: Sitter = this.her) {
    this.active = true
    this.group.visible = true
    this.sitter = sitter
    this.stand.add(sitter.group)
    this.floor.position.y = sitter.shape.floor
    sitter.reset()
    this.onAct?.('reset')
    const still = prefersReducedMotion()
    // 从侧一点慢慢转正，头发跟着落下来
    this.turn = still ? 0 : -46 * RAD
    this.goalTurn = this.speed = this.tilt = this.goalTilt = this.zoom = this.goalZoom = 0
    this.mode = 'spring'
    this.front = this.rim = this.waited = 0
    this.setState('waiting', true)
    this.clip = { near: this.camera.near, far: this.camera.far }
    this.camera.near = 0.4
    this.camera.far = 30
    this.frame()
  }

  close() {
    this.active = false
    this.group.visible = false
    this.sitter.reset()
    this.camera.near = this.clip.near
    this.camera.far = this.clip.far
    this.camera.updateProjectionMatrix()
  }

  private setState(state: 'waiting' | 'ready' | 'failed', force = false) {
    if (state === this.state && !force) return
    this.state = state
    this.onStateChange?.(state)
  }

  setAspect(aspect: number) {
    this.aspect = aspect
    if (this.active) this.frame()
  }

  setPointer(x: number, y: number, active: boolean) {
    this.pointer.x = (x / innerWidth) * 2 - 1
    this.pointer.y = -(y / innerHeight) * 2 + 1
    if (active && !this.pointer.active) this.swept.set(this.pointer.x, this.pointer.y)
    this.pointer.active = active
  }

  /** 画面上下能看到多高。竖屏按宽度装 */
  private extent(zoom = this.zoom) {
    const { shape } = this.sitter
    const full = Math.max(shape.full, shape.fullW / this.aspect), face = Math.max(shape.face, shape.faceW / this.aspect)
    return full * (face / full) ** zoom
  }

  /** 拖一个像素转多少：手像是按在主角身上转 */
  private radiansPerPixel() {
    return THREE.MathUtils.clamp((this.extent() / innerHeight) / THREE.MathUtils.lerp(...this.sitter.shape.grip, this.zoom), 0.002, 0.0065)
  }

  grab(now: number, mouse = true) {
    this.mode = 'drag'
    this.speed = 0
    this.goalTilt = this.tilt
    this.dragVelocity.start(now, mouse)
  }

  drag(dx: number, dy: number, now: number) {
    const k = this.radiansPerPixel()
    this.dragged += dx * k
    this.goalTilt = THREE.MathUtils.clamp(this.goalTilt + dy * k * 0.6, LOW, HIGH)
    this.dragVelocity.move(dx * k, 0, now)
  }

  release(now: number, cancelled = false) {
    this.speed = this.dragVelocity.end(now, cancelled || prefersReducedMotion(), this.radiansPerPixel()).x
    this.mode = 'coast'
  }

  /** 画面里的一点指着主角哪里 */
  private touch(x: number, y: number) {
    this.raycaster.setFromCamera(this.ndc.set((x / innerWidth) * 2 - 1, -(y / innerHeight) * 2 + 1), this.camera)
    // 触摸时墨镜周围 22 像素以内都算点到
    return this.state === 'ready' ? this.sitter.touch(this.raycaster.ray, fine.matches ? 0 : 22 * this.extent() / innerHeight) : null
  }

  hover(x: number, y: number) {
    const on = this.touch(x, y)
    return on && this.sitter.label(on)
  }

  clickAt(x: number, y: number) {
    const on = this.touch(x, y)
    if (on) this.act(on, false)
  }

  /** 换表情、戴墨镜、摸羊。nearer：从按钮点的，离得远或者背对着就先凑近、转过来，不然看不见 */
  act(what: Act, nearer = true) {
    if (this.state !== 'ready') return
    this.sitter.act(what)
    this.onAct?.(what)
    if (!nearer) return
    // 拉到头和肩膀占满画面；竖屏按宽度算
    const { shape } = this.sitter
    const full = this.extent(0), close = Math.max(shape.near, shape.nearW / this.aspect)
    this.goalZoom = Math.max(this.goalZoom, Math.log(full / close) / Math.log(full / this.extent(1)))
    const off = THREE.MathUtils.euclideanModulo(this.turn + Math.PI, Math.PI * 2) - Math.PI
    if (Math.abs(off) < 62 * RAD || this.mode === 'drag') return
    this.goalTurn = this.turn - off + Math.sign(off) * 24 * RAD
    this.mode = 'spring'
  }

  /** ratio < 1 拉近 */
  zoomByRatio(ratio: number) {
    if (!Number.isFinite(ratio) || ratio <= 0) return
    this.goalZoom = THREE.MathUtils.clamp(this.goalZoom - Math.log(ratio) / Math.log(this.extent(0) / this.extent(1)), 0, 1)
  }

  zoomBy(deltaY: number) {
    this.zoomByRatio(Math.exp(THREE.MathUtils.clamp(deltaY, -280, 280) * 0.0028))
  }

  private nudge(by: number) {
    if (this.mode === 'drag') return
    // 按住不放会连发：目标最多领先 50°，松手就停，不会越攒越多
    const lead = (this.mode === 'spring' ? this.goalTurn - this.turn : 0) + by
    this.goalTurn = this.turn + THREE.MathUtils.clamp(lead, -50 * RAD, 50 * RAD)
    this.mode = 'spring'
  }

  /** ← → 转，↑ ↓ 俯仰，+ − 缩放，0 复位。返回这个键用掉了没有 */
  key(event: KeyboardEvent) {
    const key = event.key.toLowerCase()
    if (key === 'arrowleft' || key === 'a') this.nudge(-24 * RAD)
    else if (key === 'arrowright' || key === 'd') this.nudge(24 * RAD)
    else if (key === 'arrowup' || key === 'w') this.goalTilt = Math.min(HIGH, this.goalTilt + 6 * RAD)
    else if (key === 'arrowdown' || key === 's') this.goalTilt = Math.max(LOW, this.goalTilt - 6 * RAD)
    else if (key === '+' || key === '=') this.zoomByRatio(0.72)
    else if (key === '-' || key === '_') this.zoomByRatio(1 / 0.72)
    else if (key === '0') {
      if (this.mode === 'drag') return true
      this.goalTurn = Math.round(this.turn / (Math.PI * 2)) * Math.PI * 2
      this.goalTilt = this.goalZoom = 0
      this.mode = 'spring'
    } else return false
    event.preventDefault()
    return true
  }

  degrade() {
    return this.sitter.degrade()
  }

  /** 镜头：绕着主角上下转，不钻到地板下面 */
  private frame() {
    const ext = this.extent()
    const { group, shape } = this.sitter
    const y = THREE.MathUtils.clamp(shape.top - 0.445 * ext, shape.fullY, shape.faceY)
    const lowest = Math.asin(THREE.MathUtils.clamp((shape.floor + 0.05 - y) / DISTANCE, -1, 1))
    const tilt = Math.max(this.tilt, lowest)
    const { camera } = this
    this.target.set(0, y, 0)
    camera.position.set(0, y + Math.sin(tilt) * DISTANCE, Math.cos(tilt) * DISTANCE)
    camera.lookAt(this.target)
    camera.fov = 2 * Math.atan(ext / 2 / DISTANCE) / RAD
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()
    this.stand.rotation.y = this.turn
    const near = THREE.MathUtils.smoothstep(this.zoom, 0, 0.8)
    group.position.x = -THREE.MathUtils.lerp(shape.fullAxis[0], shape.faceAxis[0], near)
    group.position.z = -THREE.MathUtils.lerp(shape.fullAxis[1], shape.faceAxis[1], near)
    this.stand.updateMatrixWorld(true)
    this.toModel.value.copy(group.matrixWorld).invert()
    this.backdrop.uAspect.value = this.aspect
    return y - ext / 2
  }

  update(dt: number) {
    const still = prefersReducedMotion()
    const before = this.turn
    this.turn += this.dragged   // 松手那一帧也可能还有没用掉的
    if (this.mode === 'coast') {
      const friction = this.dragVelocity.mouse ? 2.4 : 2
      this.turn += this.speed * coastStep(dt, friction)
      this.speed *= Math.exp(-dt * friction)
      if (Math.abs(this.speed) < 0.01) {
        this.speed = 0
        this.mode = 'idle'
      }
    } else if (this.mode === 'spring') {
      const omega = still ? 12 : 3.6
      const steps = Math.max(1, Math.ceil(dt * 120))
      const h = dt / steps
      for (let i = 0; i < steps; i++) {
        this.speed += (-omega * omega * (this.turn - this.goalTurn) - 2 * omega * this.speed) * h
        this.turn += this.speed * h
      }
      if (Math.abs(this.turn - this.goalTurn) < 1e-3 && Math.abs(this.speed) < 0.01) {
        this.speed = 0
        this.mode = 'idle'
      }
    }
    this.dragged = 0
    const turned = this.turn - before
    const ease = (rate: number) => 1 - Math.exp(-dt * rate)
    this.tilt += (this.goalTilt - this.tilt) * ease(still ? 30 : 12)
    this.zoom += (this.goalZoom - this.zoom) * ease(still ? 30 : 6.5)

    // 先只亮轮廓光，特写版到齐再亮正面的灯；等太久就先用影厅版
    const { sitter } = this
    this.waited += dt
    const shown = sitter.level !== 'none'
    const lit = this.state === 'ready' || sitter.level === 'full' || (shown && (this.waited > PATIENCE || sitter.failed))
    this.setState(lit ? 'ready' : !shown && sitter.failed ? 'failed' : 'waiting')
    this.rim += ((shown ? 1 : 0) - this.rim) * ease(still ? 30 : 3.4)
    this.front += ((lit && (this.waited > 0.9 || still) ? 1 : 0) - this.front) * ease(still ? 30 : 1.9)
    this.backdrop.uLevel.value = 0.12 + 0.16 * this.rim + 0.72 * this.front

    const bottom = this.frame()
    const { camera, pointer } = this
    // 看鼠标：取镜头前一点的平面上光标指着的位置；没有鼠标就看镜头
    this.look.copy(camera.position)
    if (pointer.active && this.mode !== 'drag') this.look.set(pointer.x, pointer.y, 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(DISTANCE * 0.62).add(camera.position)
    let ray: THREE.Ray | null = null
    if (pointer.active && this.mode !== 'drag') {
      if (this.held) this.swept.set(pointer.x, pointer.y)
      this.raycaster.setFromCamera(this.swept, camera)
      this.sweptRay.copy(this.raycaster.ray)
      this.raycaster.setFromCamera(this.ndc.set(pointer.x, pointer.y), camera)
      ray = this.raycaster.ray
    }
    this.swept.set(pointer.x, pointer.y)
    this.held = this.mode === 'drag'
    studioRig(this.lights, this.front, this.rim)
    this.lights.dir.forEach((dir, i) => this.ground.uDir.value[i].copy(dir).applyAxisAngle(UP, -this.turn))
    this.ground.uFloor.value = sitter.floor.value
    this.floor.visible = !!sitter.floor.value
    const view: SitterView = {
      camera, height: this.canvas.height, now: shared.uTime.value, turn: turned, speed: dt > 0 ? turned / dt : 0, look: this.look,
      lights: this.lights, front: this.front, rim: this.rim, bottom, ray, swept: this.sweptRay, still,
    }
    sitter.update(dt, view)
  }
}
