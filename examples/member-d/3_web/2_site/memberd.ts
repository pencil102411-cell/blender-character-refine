// 成员D：模型的加载、拼装、每帧的头发、眨眼、视线和呼吸。放在哪、转多少、开多亮的灯由使用的地方（studio.ts、memberStage.ts）决定。
// 先下影厅版（memberd-base.bin），再补特写版（memberd-full.bin），解码都在后台线程。做法见 references/08、09。
import * as THREE from 'three'
import { mediaUrl } from '../modules/mediaUrl'
import { HairSim } from './hairSim'
import { MOODS, Shades, touchHead } from './memberdActs'
import { decodeMember, MORPH_W, type HairData, type MemberData, type MeshData } from './memberdData'
import {
  BODY_FRAGMENT, BODY_VERTEX, EYE_FRAGMENT, EYE_VERTEX, HAIR_FRAGMENT, HAIR_VERTEX, HEAD_FRAGMENT, HEAD_VERTEX, lightRing,
} from './memberdShader'
import type { MemberMessage, MemberRequest } from './memberdWorker'

const RAD = Math.PI / 180
/** 两眼中间（模型坐标），视线从这里出发 */
const EYES = new THREE.Vector3(0, 0.387, -0.07)
const UP = new THREE.Vector3(0, 1, 0)
/** 头和眼球各能转多少；看向的地方超出太多就收回来 */
const HEAD_YAW = 30 * RAD, EYE_YAW = 20 * RAD, HEAD_PITCH = 9 * RAD, EYE_PITCH = 12 * RAD
const LOOK_LIMIT = 62 * RAD

/** 五盏灯：方位、仰角（度，世界坐标，0 是正前）、强度、颜色。照 v3 渲染图拟合，正面柔光是第 1 盏，2、3 是身后的轮廓光 */
export const MEMBER_LIGHTS = [
  { az: 32, el: 28, power: 9, color: [1, 0.97, 0.95] },
  { az: -50, el: 10, power: 2.2, color: [0.9, 0.93, 1] },
  { az: 150, el: 35, power: 11, color: [1, 0.78, 0.66] },
  { az: -150, el: 35, power: 8, color: [0.75, 0.8, 1] },
  { az: 4, el: -14, power: 2.6, color: [1, 0.97, 0.95] },
]
/** 方位、仰角（度）→ 世界里的方向 */
export const lightDirection = (az: number, el: number) => new THREE.Vector3(Math.sin(az * RAD) * Math.cos(el * RAD), Math.sin(el * RAD), Math.cos(az * RAD) * Math.cos(el * RAD))
/** 照着她的五盏灯（世界方向、颜色）和环境光。第几盏干什么是固定的：0 主光，1 侧面补光，2、3 身后的轮廓光，4 低处补光 */
export interface LightRig { dir: THREE.Vector3[]; color: THREE.Vector3[]; ambient: THREE.Vector3; glint: number }
const STUDIO_COLORS = MEMBER_LIGHTS.map((l) => new THREE.Vector3().fromArray(l.color).multiplyScalar(l.power / (Math.PI * 1.69)))
export const newRig = (): LightRig => ({ dir: MEMBER_LIGHTS.map((l) => lightDirection(l.az, l.el)), color: vec3s(5), ambient: new THREE.Vector3(), glint: 0 })
/** 摄影棚的灯：正面的开到 key，身后的轮廓光开到 rim（0–1） */
export function studioRig(rig: LightRig, key: number, rim: number) {
  rig.color.forEach((color, i) => color.copy(STUDIO_COLORS[i]).multiplyScalar(i === 2 || i === 3 ? rim : key))
  rig.ambient.set(0.42, 0.42, 0.44).multiplyScalar(0.62 * Math.PI * (key * 0.94 + rim * 0.06))
  rig.glint = key
  return rig
}

const vec3s = (n: number) => Array.from({ length: n }, () => new THREE.Vector3())
const vec4s = (n: number) => Array.from({ length: n }, () => new THREE.Vector4())
type Uniforms = Record<string, THREE.IUniform>

/** 每一层毛可以按距离减量、加粗 */
interface Coat { geometry: THREE.InstancedBufferGeometry; thick: THREE.IUniform<number>; n: number; all: number; tiers: number[] }
interface Model { group: THREE.Group; long: Coat; bang: Coat; fur: Coat; furMesh: THREE.Mesh; textures: THREE.Texture[]; dispose(): void }

type Prepare = (object: THREE.Object3D, textures: THREE.Texture[]) => Promise<unknown>

export interface MemberView {
  camera: THREE.PerspectiveCamera
  /** 画布有多高（物理像素） */
  height: number
  /** 这一帧人转过的弧度、转得多快（弧度每秒） */
  turn: number
  speed: number
  /** 看着世界里的哪一点；null 是看着前方 */
  look: THREE.Vector3 | null
  lights: LightRig
  /** 皮草在不在画面里 */
  fur: boolean
  /** 系统开了“减少动态效果” */
  still: boolean
  /** 头发要不要算物理：坐在影厅舞台上时不算 */
  loose: boolean
}

export class MemberD {
  readonly group = new THREE.Group()
  level: 'none' | 'base' | 'full' = 'none'
  state: 'idle' | 'loading' | 'ready' | 'failed' = 'idle'
  /** 毛量还能再减几成：显卡跟不上时由 degrade 往下调 */
  private quality = 1
  private view: MemberView | null = null
  private model: Model | null = null
  private sim: HairSim | null = null
  private guide: THREE.DataTexture | null = null
  /** 每帧变的参数，所有材质共用 */
  readonly uniforms = {
    uDir: { value: vec3s(5) }, uCol: { value: vec3s(5) }, uVa: { value: vec4s(5) }, uVb: { value: vec4s(5) },
    uAmb: { value: new THREE.Vector3() }, uExp: { value: 2 ** 0.45 }, uClay: { value: 0 }, uCam: { value: new THREE.Vector3() }, uPx: { value: 0 },
    uHead: { value: new THREE.Vector4(0, 0, 0, 1) }, uBreath: { value: 0 }, uSwing: { value: 0 }, uLift: { value: 0 }, uEar: { value: vec4s(2).map((v) => v.set(0, 0, 0, 1)) }, uShade: { value: new THREE.Vector4() },
    uComb: { value: new THREE.Vector4() }, uCombDir: { value: new THREE.Vector3(0, 0, -1) },
    uW: { value: new Float32Array(6) }, uBlink: { value: new THREE.Vector2() }, uSquint: { value: 0 }, uLidUp: { value: 0 },
    uGaze: { value: new THREE.Vector4(0, 0, 0, 1) }, uGlint: { value: 0 }, uGuide: { value: null as THREE.Texture | null },
  }
  /** 头和头发的可见度按“灯相对头”的方位取；眼球整个在跟着头转的坐标系里算 */
  private headRing = { uVa: { value: vec4s(5) }, uVb: { value: vec4s(5) } }
  private eyeFrame = { uDir: { value: vec3s(5) }, uCam: { value: new THREE.Vector3() } }

  // 神态
  private headYaw = 0
  private headPitch = 0
  private eyeYaw = 0
  private eyePitch = 0
  private following = true
  private dart = new THREE.Vector2()
  private dartIn = 1
  private blinkIn = 2.2
  private blinkAt = -1
  private flinch = 0
  /** 现在的表情（MOODS 里第几个）、换上多久了、各项正走到哪 */
  mood = 0
  private moodFor = 9
  private poise = { w: [0, 0, 0, 0, 0, 0], squint: 0, pitch: 0, yaw: 0, roll: 0, away: 0 }
  readonly shades = new Shades()
  /** 戴稳墨镜后从镜片上方看你一眼，还剩几秒 */
  private peek = 0
  /** 指尖现在指着哪、上一帧指着哪 */
  private finger = { on: false, ray: new THREE.Ray(), last: new THREE.Ray() }
  private headRay = new THREE.Ray()
  private lastRay = new THREE.Ray()
  private breath = 0
  private swing = new Pendulum(2.1, 0.32)
  private earSide = [new Pendulum(1.75, 0.1), new Pendulum(1.62, 0.1)]
  private earFront = [new Pendulum(1.7, 0.1), new Pendulum(1.8, 0.1)]
  private lastSpeed = 0
  private euler = new THREE.Euler(0, 0, 0, 'YXZ')
  private quat = new THREE.Quaternion()
  private world = new THREE.Quaternion()
  private local = new THREE.Vector3()

  /** light：手机，没有多重采样，毛量减半、曲线不细分 */
  constructor(private light: boolean) {
    this.group.name = 'MemberD'
  }

  /**
   * 开始下载，重复调用没有副作用，失败过的会重来。影厅舞台上只要影厅版（full 为 false），进摄影棚再补特写版。
   * prepare：露面前先编译着色器、把贴图传进显存，免得卡住那一帧
   */
  load(prepare: Prepare, full: boolean): Promise<void> {
    if (this.state === 'loading') return full && !this.wantFull ? (this.wantFull = true, this.job = this.job.then(() => this.load(prepare, true))) : this.job
    if (this.level === 'full' || (this.level === 'base' && !full)) return Promise.resolve()
    this.state = 'loading'
    this.wantFull = full
    this.job = (async () => {
      try {
        if (!this.floor.value) {
          const map = await new THREE.TextureLoader().loadAsync(mediaUrl('models/memberd_floor.webp'))
          map.flipY = false
          map.generateMipmaps = false
          map.minFilter = THREE.LinearFilter
          this.floor.value = map
        }
        for await (const data of memberStages(this.level === 'none', full)) {
          const model = await this.build(data)
          await prepare(model.group, model.textures)
          this.show(model, data)
        }
        this.state = 'ready'
      } catch (err) {
        // 特写版没下来：留着影厅版，下次进来再试
        this.state = 'failed'
        console.warn('[MemberD] 成员D 没加载全', err)
      }
    })()
    return this.job
  }
  private job = Promise.resolve()
  private wantFull = false
  /** 脚下的影子图，摄影棚的地面和影厅的舞台木板都用 */
  readonly floor = { value: null as THREE.Texture | null }

  private show(model: Model, data: MemberData) {
    if (!this.sim) {
      const { rest, n, k, longN } = data.guide
      this.sim = new HairSim(rest, n, k, longN)
      this.guide = new THREE.DataTexture(this.sim.shift, k, n, THREE.RGBAFormat, THREE.FloatType)
      this.guide.needsUpdate = true
      this.uniforms.uGuide.value = this.guide
    }
    const old = this.model
    this.model = model
    this.level = data.level
    this.group.add(model.group)
    if (!old) return
    this.group.remove(old.group)
    old.dispose()
  }

  private async build(data: MemberData): Promise<Model> {
    const full = data.level === 'full'
    const loader = new THREE.TextureLoader()
    const texture = async (name: string, color: boolean) => {
      const map = await loader.loadAsync(mediaUrl(`models/${name}.webp`))
      map.flipY = false
      map.anisotropy = 8
      if (color) map.colorSpace = THREE.SRGBColorSpace
      return map
    }
    const size = full ? '' : '_s'
    const [face, col, nrm, rgh, sclera] = await Promise.all([
      texture(`memberd_face${size}`, true), texture(`memberd_col${size}`, true), texture(`memberd_nrm${size}`, false), texture(`memberd_rgh${size}`, false),
      texture('memberd_eye', true),
    ])
    const group = new THREE.Group()
    const u = this.uniforms
    const common: Uniforms = { ...u }
    const material = (vertexShader: string, fragmentShader: string, uniforms: Uniforms, options: THREE.ShaderMaterialParameters = {}) =>
      new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, side: THREE.DoubleSide, ...options })
    const add = (geometry: THREE.BufferGeometry, mat: THREE.Material, order: number) => {
      const mesh = new THREE.Mesh(geometry, mat)
      mesh.frustumCulled = false
      mesh.renderOrder = order
      group.add(mesh)
      return mesh
    }
    const attributes = (geometry: THREE.BufferGeometry, list: Record<string, [Float32Array, number]>) => {
      for (const [key, [array, width]] of Object.entries(list)) geometry.setAttribute(key, new THREE.BufferAttribute(array, width))
    }
    const blended = {
      blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor, depthWrite: false,
    } as const

    // 头。顺序：脸 → 眼球 → 耳朵和脖子（写深度，挡住后面的头发）→ 额头（不写深度，免得挡住眼球）→ 头发
    const { head, morph } = data
    const morphs = new THREE.DataTexture(morph.data as Float32Array<ArrayBuffer>, MORPH_W, morph.rows * 12, THREE.RGBAFormat, THREE.FloatType)
    morphs.needsUpdate = true
    const eyeCenters = head.eyes.map((e) => new THREE.Vector3().fromArray(e.c))
    const skin: Uniforms = { ...common, ...this.headRing, uMap: { value: face }, uMorph: { value: morphs }, uRows: { value: morph.rows }, uEyeC: { value: eyeCenters } }
    const shared = new THREE.BufferGeometry()
    shared.setIndex(new THREE.BufferAttribute(head.idx, 1))
    attributes(shared, { position: [head.pos, 3], normal: [head.nor, 3], uv: [head.uv, 2], tone: [head.tone, 4], lid: [head.lid, 4], v0: [head.v0, 4], v1: [head.v1, 4] })
    const part = (ids: number[], mat: THREE.Material, order: number) => {
      const geometry = new THREE.BufferGeometry()
      geometry.setIndex(shared.index)
      for (const key in shared.attributes) geometry.setAttribute(key, shared.attributes[key])
      const groups = head.groups.filter((g) => ids.includes(g[2]))
      geometry.setDrawRange(Math.min(...groups.map((g) => g[0])), groups.reduce((sum, g) => sum + g[1], 0))
      add(geometry, mat, order)
    }
    part([0, 6], material(HEAD_VERTEX, HEAD_FRAGMENT, skin), 0)
    part([5], material(HEAD_VERTEX, HEAD_FRAGMENT, skin, { defines: { KNIT_COLLAR: 1 } }), 0)
    part([2, 3, 4], material(HEAD_VERTEX, HEAD_FRAGMENT, skin, { ...blended, depthWrite: true, defines: { CUT: 0.25, PULL: '0.0003' } }), 1)
    part([1], material(HEAD_VERTEX, HEAD_FRAGMENT, skin, { ...blended, side: THREE.FrontSide, defines: { PULL: '0.0003' } }), 1)
    head.eyes.forEach((eye, i) => {
      const mat = material(EYE_VERTEX, EYE_FRAGMENT, {
        ...common, ...this.eyeFrame, uSclera: { value: sclera }, uEyeC: { value: eyeCenters }, uEyeR: { value: head.er }, uIris: { value: head.eyes[0].iris },
      }, { defines: { EYE: i } })
      add(new THREE.SphereGeometry(head.er, 96, 64), mat, 0)
      // 眼角那层薄膜
      const [rows, cols] = head.web
      const index: number[] = []
      for (let a = 0; a < rows - 1; a++) {
        for (let b = 0; b < cols - 1; b++) {
          const k = a * cols + b
          index.push(k, k + 1, k + cols, k + 1, k + cols + 1, k + cols)
        }
      }
      const web = new THREE.BufferGeometry()
      attributes(web, { position: [head.webs[i], 3] })
      web.setIndex(index)
      add(web, mat, 0)
    })
    await breathe()

    // 身体和椅子；镜片画两遍：先把后面滤红，再叠反光
    const cloth: Uniforms = { ...common, uBCol: { value: col }, uBNrm: { value: nrm }, uBRgh: { value: rgh } }
    const meshOf = (m: MeshData) => {
      const geometry = new THREE.BufferGeometry()
      attributes(geometry, { position: [m.pos, 3], normal: [m.nor, 3], uv: [m.uv, 2], kind: [m.kind, 2], v0: [m.v0, 4], v1: [m.v1, 4] })
      geometry.setIndex(new THREE.BufferAttribute(m.idx, 1))
      return geometry
    }
    const body = meshOf(data.body)
    const solid = data.body.idx.length - data.body.lens
    const glass = new THREE.BufferGeometry()
    glass.setIndex(body.index)
    for (const key in body.attributes) glass.setAttribute(key, body.attributes[key])
    body.setDrawRange(0, solid)
    glass.setDrawRange(solid, data.body.lens)
    add(body, material(BODY_VERTEX, BODY_FRAGMENT, cloth), 0)
    add(meshOf(data.chair), material(BODY_VERTEX, BODY_FRAGMENT, common, { defines: { CHAIR: 1 }, side: THREE.FrontSide }), 0)
    for (const pass of [1, 2]) {
      add(glass, material(BODY_VERTEX, BODY_FRAGMENT, cloth, {
        ...blended, defines: { LENS: pass }, side: THREE.FrontSide,
        blendSrc: pass === 1 ? THREE.ZeroFactor : THREE.OneFactor, blendDst: pass === 1 ? THREE.SrcColorFactor : THREE.OneFactor,
      }), 3 + pass)
    }
    await breathe()

    // 毛发：长发写深度；刘海薄，用普通半透明叠加、不写深度，排在长发后面
    const smooth = this.light || !full ? 1 : 2
    const textures = [face, col, nrm, rgh, sclera, morphs]
    const points = (d: HairData) => {
      const map = new THREE.DataTexture(d.pts as Uint32Array<ArrayBuffer>, d.per * d.K, d.rows, THREE.RGBAIntegerFormat, THREE.UnsignedIntType)
      map.internalFormat = 'RGBA32UI'
      map.needsUpdate = true
      textures.push(map)
      return map
    }
    const coat = (d: HairData, map: THREE.Texture, first: number, n: number, look: Uniforms, defines: Record<string, number>, order: number, sub: number, options = {}) => {
      const geometry = new THREE.InstancedBufferGeometry()
      const [ribbon, index] = strip(d.K, sub)
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ribbon), 3))
      geometry.setIndex(index)
      const own = (array: Float32Array) => new THREE.InstancedBufferAttribute(array.subarray(first * 4, (first + n) * 4), 4)
      geometry.setAttribute('hcol', own(d.col))
      geometry.setAttribute('hrad', own(d.rad))
      if (d.bind.length) geometry.setAttribute('bind', own(d.bind))
      geometry.instanceCount = n
      const thick = { value: 1 }
      const mat = material(HAIR_VERTEX, HAIR_FRAGMENT, {
        ...common, ...look, uPts: { value: map }, uLo: { value: new THREE.Vector3().fromArray(d.lo) }, uStep: { value: d.step }, uFirst: { value: first }, uThick: thick, uHC: { value: 1.15 },
      }, { defines: { K: d.K, PER: d.per, ...(sub > 1 ? { SUB: sub } : {}), ...defines }, ...options })
      return { mesh: add(geometry, mat, order), geometry, thick, n }
    }
    const hairMap = points(data.hair)
    const hairLook = { ...this.headRing, ...HAIR_LOOK }
    const { longN, tiers, all } = data.hair
    const long = coat(data.hair, hairMap, 0, longN, hairLook, {}, 2, 1)
    const bangN = data.hair.n - longN
    const bang = coat(data.hair, hairMap, longN, bangN, hairLook, { BANG: 1 }, 3, smooth, blended)
    const fur = coat(data.fur, points(data.fur), 0, data.fur.n, FUR_LOOK, { STILL: 1 }, 2, smooth)
    return {
      group, furMesh: fur.mesh, textures,
      long: { ...long, all, tiers }, bang: { ...bang, all: 3000, tiers: [] }, fur: { ...fur, all: data.fur.all, tiers: data.fur.tiers },
      dispose() {
        group.traverse((object) => {
          if (!(object instanceof THREE.Mesh)) return
          object.geometry.dispose()
          ;(object.material as THREE.Material).dispose()
        })
        textures.forEach((map) => map.dispose())
      },
    }
  }

  /** 换场景时调用：头发回到原样，神态归零 */
  reset() {
    this.sim?.reset()
    if (this.guide) this.guide.needsUpdate = true
    this.headYaw = this.headPitch = this.eyeYaw = this.eyePitch = this.flinch = this.lastSpeed = 0
    this.following = true
    this.quality = 1
    this.uniforms.uClay.value = 0
    this.group.visible = true
    this.mood = 0
    this.moodFor = 9
    this.poise = { w: [0, 0, 0, 0, 0, 0], squint: 0, pitch: 0, yaw: 0, roll: 0, away: 0 }
    this.shades.reset()
    this.peek = this.uniforms.uComb.value.w = 0
    this.finger.on = false
    this.blinkAt = -1
    this.blinkIn = 1.6
    for (const p of [this.swing, ...this.earSide, ...this.earFront]) p.reset()
  }

  /** 显卡跟不上：再少画一些毛。返回真的少画了没有 */
  degrade() {
    if (!this.model || !this.view) return false
    const { long, fur } = this.model
    const drawn = () => long.geometry.instanceCount + fur.geometry.instanceCount
    const before = drawn()
    while (this.quality > 0.36) {
      this.quality *= 0.7
      this.pickTier(this.view)
      if (drawn() < before) return true
    }
    return false
  }

  update(dt: number, view: MemberView) {
    if (!this.model) return
    this.view = view
    const u = this.uniforms
    this.group.updateWorldMatrix(true, false)
    this.group.getWorldQuaternion(this.world)
    const headBefore = this.headYaw
    if (this.shades.update(dt, view.still, u.uShade.value) && !view.still) this.peek = 2.4
    this.peek = Math.max(0, this.peek - dt)
    this.look(dt, view)
    this.face(dt, view)
    this.swingAll(dt, view)
    this.comb(dt, view)

    // 头转得快时头发也有惯性；平时慢慢看过来的那点动作不算，免得物理一直醒着
    const nod = this.headYaw - headBefore
    const turn = view.turn * (view.still ? 0.25 : 1) + (Math.abs(nod) > 0.5 * dt ? nod * 0.6 : 0)
    if (view.loose && this.sim?.step(dt, turn) && this.guide) this.guide.needsUpdate = true

    // 扭头或甩发时，搭在肩上的头发不扎进大衣
    u.uLift.value = 0.045 * Math.min(1, Math.max(Math.abs(this.headYaw) / (20 * RAD), (this.sim?.reach ?? 0) / 0.02))
    this.shine(view)
    this.pickTier(view)
    u.uGlint.value = view.lights.glint
  }

  /** 视线：先动眼睛，头慢一拍跟上；要看的地方在身后就收回来 */
  private look(dt: number, { look, still, speed, camera }: MemberView) {
    let yaw = 0, pitch = 0
    if (look && !still) {
      this.group.worldToLocal(this.peek ? this.local.setFromMatrixPosition(camera.matrixWorld) : this.local.copy(look)).sub(EYES)
      yaw = Math.atan2(this.local.x, this.local.z)
      pitch = Math.atan2(this.local.y, Math.hypot(this.local.x, this.local.z))
      // 快到边上时留一点余量，不会在临界角来回犹豫
      this.following = Math.abs(yaw) < LOOK_LIMIT * (this.following ? 1.12 : 0.94)
      if (!this.following) yaw = pitch = 0
    }
    const clamp = THREE.MathUtils.clamp
    const ease = (rate: number) => 1 - Math.exp(-dt * rate)
    // 人在快转时脖子绷着，先不找人
    const calm = 1 / (1 + Math.abs(speed) * 0.35)
    // 戴着墨镜时收一点下巴，从镜片上方看人
    const { poise } = this
    const chin = poise.pitch - 6 * this.shades.at
    this.headYaw += (clamp(yaw * 0.62 + poise.yaw * RAD, -HEAD_YAW, HEAD_YAW) - this.headYaw) * ease(3.2 * calm)
    this.headPitch += (clamp(pitch * 0.45, -HEAD_PITCH, HEAD_PITCH) + chin * RAD - this.headPitch) * ease(3.2 * calm)
    this.dartIn -= dt
    if (this.dartIn < 0) {
      this.dartIn = 0.5 + Math.random() * 1.9
      if (!still) this.dart.set((Math.random() - 0.5) * 3.2 * RAD, (Math.random() - 0.5) * 1.6 * RAD)
    }
    let side = poise.away * RAD, up = 0
    // 刚换成不耐烦：先翻个白眼，再把眼睛挪开
    if (MOODS[this.mood].away && this.moodFor < 1.15 && !still) {
      const t = this.moodFor / 1.15
      side = THREE.MathUtils.lerp(9, -13, THREE.MathUtils.smoothstep(t, 0.15, 0.9)) * RAD
      up = Math.sin(Math.min(1, t * 1.15) * Math.PI) * 15 * RAD
    }
    this.eyeYaw += (clamp(yaw - this.headYaw + this.dart.x + side, -EYE_YAW, EYE_YAW) - this.eyeYaw) * ease(side ? 14 : 22)
    this.eyePitch += (clamp(pitch - this.headPitch + this.dart.y + up, -EYE_PITCH, EYE_PITCH) - this.eyePitch) * ease(up ? 14 : 22)
    const u = this.uniforms
    const set = (to: THREE.Vector4, x: number, y: number, z = 0) => {
      this.quat.setFromEuler(this.euler.set(-x, y, z))
      to.set(this.quat.x, this.quat.y, this.quat.z, this.quat.w)
    }
    set(u.uHead.value, this.headPitch, this.headYaw, poise.roll * RAD)
    set(u.uGaze.value, this.eyePitch, this.eyeYaw)
    u.uLidUp.value = this.eyePitch
  }

  /** 眨眼 2.5–6 秒一次；转得太快会皱眉闭眼 */
  private face(dt: number, { speed, still }: MemberView) {
    const goal = still ? 0 : THREE.MathUtils.smoothstep(Math.abs(speed), 5, 8.5)
    this.flinch += (goal - this.flinch) * (1 - Math.exp(-dt * (goal > this.flinch ? 12 : 5)))
    this.blinkIn -= dt
    if (this.blinkIn < 0) {
      this.blinkIn = 2.5 + Math.random() * 3.5
      if (!still) this.blinkAt = 0
    }
    let shut = 0
    if (this.blinkAt >= 0) {
      // 合上 0.07 秒，停 0.04 秒，睁开 0.16 秒
      this.blinkAt += dt
      const t = this.blinkAt
      shut = t < 0.07 ? t / 0.07 : t < 0.11 ? 1 : 1 - (t - 0.11) / 0.16
      if (t >= 0.27) {
        this.blinkAt = -1
        shut = 0
      }
      shut = shut * shut * (3 - 2 * shut)
    }
    const u = this.uniforms
    // 半闭的时间要短，不然像没睡醒
    u.uBlink.value.setScalar(Math.max(shut, THREE.MathUtils.smoothstep(this.flinch, 0.3, 0.75) * 0.96))
    this.moodFor += dt
    const { poise } = this
    const mood = MOODS[this.mood]
    const k = 1 - Math.exp(-dt * (still ? 30 : 7))
    for (const key of ['squint', 'pitch', 'yaw', 'roll', 'away'] as const) poise[key] += (mood[key] - poise[key]) * k
    // 从镜片上方看人的那一眼：勾一下左嘴角、抬一点眉
    const wink = THREE.MathUtils.smoothstep(this.peek, 0, 0.3) * THREE.MathUtils.smoothstep(2.4 - this.peek, 0.1, 0.4)
    for (let i = 0; i < 6; i++) {
      const goal = Math.max(mood.w[i], i === 3 ? wink * 0.9 : i === 2 ? wink * 0.6 : 0)
      poise.w[i] += (goal - poise.w[i]) * k
      const wince = i === 1 ? 0.75 : i === 5 ? 0.45 : 0
      u.uW.value[i] = Math.max(poise.w[i], this.flinch * wince)
    }
    u.uSquint.value = Math.max(poise.squint, this.flinch * 0.4)
    this.breath = (this.breath + dt * 1.55) % (Math.PI * 2)
    u.uBreath.value = still ? 0 : Math.sin(this.breath)
  }

  /** 皮草整体轻摆、耳坠像钟摆：都由人转动的加速度带起来 */
  private swingAll(dt: number, { speed, still }: MemberView) {
    const push = THREE.MathUtils.clamp((speed - this.lastSpeed) / Math.max(dt, 1e-3), -90, 90) * (still ? 0.2 : 1)
    this.lastSpeed = speed
    const u = this.uniforms
    u.uSwing.value = this.swing.step(dt, push * 0.75, 0.09)
    for (const e of [0, 1]) {
      const side = e ? -1 : 1
      // 加速时往后甩，一直转时被离心力往外带
      const front = this.earFront[e].step(dt, push * side * 0.9, 0.75)
      const out = this.earSide[e].step(dt, speed * speed * 0.35, 0.6)
      this.quat.setFromEuler(this.euler.set(front, 0, side * out))
      u.uEar.value[e].set(this.quat.x, this.quat.y, this.quat.z, this.quat.w)
    }
  }

  /** 灯固定在世界里，换算到人的坐标系 */
  private shine({ camera, lights }: MemberView) {
    const u = this.uniforms
    const back = this.quat.copy(this.world).invert()
    lights.dir.forEach((dir, i) => {
      const d = u.uDir.value[i].copy(dir).applyQuaternion(back)
      u.uCol.value[i].copy(lights.color[i])
      lightRing(d.x, d.z, u.uVa.value[i], u.uVb.value[i])
      const h = this.eyeFrame.uDir.value[i].copy(d).applyAxisAngle(UP, -this.headYaw)
      lightRing(h.x, h.z, this.headRing.uVa.value[i], this.headRing.uVb.value[i])
    })
    u.uAmb.value.copy(lights.ambient)
    this.group.worldToLocal(u.uCam.value.setFromMatrixPosition(camera.matrixWorld))
    // 眼球：镜头也换到跟着头转的坐标系里
    const q = u.uHead.value
    this.quat.set(-q.x, -q.y, -q.z, q.w)
    this.eyeFrame.uCam.value.copy(u.uCam.value).sub(PIVOT).applyQuaternion(this.quat).add(PIVOT)
  }

  // ---------- 互动 ----------
  /** 换成第几个表情；不给就换下一个 */
  setMood(index = (this.mood + 1) % MOODS.length) {
    this.mood = index
    this.moodFor = 0
    this.blinkAt = 0
  }

  /** 戴上墨镜，或者推回头顶 */
  toggleShades() {
    this.shades.on = !this.shades.on
    this.peek = 0
  }

  /** 世界里的一条射线指着她的墨镜、脸，还是都不是。reach：手指粗，墨镜周围多远（模型单位）也算点到 */
  touch(ray: THREE.Ray, reach = 0) {
    if (!this.model) return null
    const q = this.uniforms.uHead.value
    this.quat.set(-q.x, -q.y, -q.z, q.w)
    this.toModel(ray, this.headRay)
    this.headRay.origin.sub(PIVOT).applyQuaternion(this.quat).add(PIVOT)
    this.headRay.direction.applyQuaternion(this.quat)
    return touchHead(this.headRay, this.shades, reach)
  }

  /**
   * 光标现在指着哪；null 是移开了、正在拖，或者是触摸。
   * last 是上一帧光标在屏幕上的位置按现在的镜头算出来的：只认光标自己的移动，人在转、镜头在拉近都不算划头发
   */
  point(ray: THREE.Ray | null, last: THREE.Ray | null = ray) {
    this.finger.on = !!ray
    if (!ray || !last) return
    this.finger.ray.copy(ray)
    this.finger.last.copy(last)
  }

  /** 光标划过头发：那里的发丝往两边让开，还会被带着走一点；停下来就慢慢合上 */
  private comb(dt: number, { still, loose }: MemberView) {
    const { finger, sim } = this
    const { value: open } = this.uniforms.uComb
    let goal = 0
    if (finger.on && loose && !still && sim && dt > 0 && this.touch(finger.ray) !== 'face') {
      const from = this.toModel(finger.last, this.lastRay).direction
      const { origin, direction } = this.toModel(finger.ray, this.headRay)
      const near = sim.stroke(origin, direction, this.headYaw, from)
      if (near > 0) {
        goal = THREE.MathUtils.smoothstep(direction.distanceTo(from) * near / dt, 0.02, 0.2)
        this.uniforms.uCombDir.value.copy(direction)
        // 拨开的口子跟着指尖走，慢半拍；合着的时候直接跳过去
        const at = this.local.copy(origin).addScaledVector(direction, near)
        const follow = open.w < 0.05 ? 1 : 1 - Math.exp(-dt * 22)
        open.x += (at.x - open.x) * follow
        open.y += (at.y - open.y) * follow
        open.z += (at.z - open.z) * follow
      }
    }
    open.w += (goal - open.w) * (1 - Math.exp(-dt * (goal > open.w ? 14 : 1.8)))
    if (open.w < 0.002) open.w = 0
  }

  private toModel(ray: THREE.Ray, out: THREE.Ray) {
    this.group.worldToLocal(out.origin.copy(ray.origin))
    out.direction.copy(ray.direction).applyQuaternion(this.back.copy(this.world).invert())
    return out
  }
  private back = new THREE.Quaternion()

  /** 发丝不到一个像素宽时，少画几根、每根加粗 */
  private pickTier({ camera, height, fur }: MemberView) {
    const { long, bang, fur: coat, furMesh } = this.model!
    const pixel = 2 * Math.tan(camera.fov * RAD / 2) / height
    this.uniforms.uPx.value = pixel
    const unit = pixel * this.uniforms.uCam.value.length()
    const quality = this.quality * (this.light ? 0.5 : 1)
    const pick = (c: Coat, need: number, power: number) => {
      const want = Math.min(1, need) * quality * c.all * 0.92
      const n = Math.min(c.tiers.find((t) => t >= want) ?? c.tiers[c.tiers.length - 1], c.n)
      c.geometry.instanceCount = n
      c.thick.value = (n / c.all) ** -power
    }
    pick(long, Math.max(0.08, 0.00038 / unit), 0.92)
    pick(coat, Math.max(0.1, 0.0011 / unit), 0.9)
    bang.thick.value = (bang.n / bang.all) ** -0.9
    furMesh.visible = fur
  }
}

const PIVOT = new THREE.Vector3(0, 0.285, -0.128)
const breathe = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

/** 一根毛的面片条：sub>1 时每段再细分，近看不出折角 */
function strip(K: number, sub: number): [number[], number[]] {
  const ribbon: number[] = [], index: number[] = []
  for (let j = 0; j < (K - 1) * sub + 1; j++) {
    ribbon.push(-1, j / sub, 0, 1, j / sub, 0)
    if (j) index.push(2 * j - 2, 2 * j - 1, 2 * j, 2 * j - 1, 2 * j + 1, 2 * j)
  }
  return [ribbon, index]
}

const fit = (hk: number[], hp: number[], hq: number[], hs: number[], hg: number[]): Uniforms => {
  const v = (a: number[]) => ({ value: new THREE.Vector4().fromArray(a) })
  return { uHK: v(hk), uHP: v(hp), uHQ: v(hq), uHS: v(hs), uHG: { value: hg } }
}
/** 头发、皮草的明暗：照 v3 渲染图拟合出来的数 */
const HAIR_LOOK = fit([1.524, 0.272, 0.699, 20.973], [4.0, 0.325, 1.31, 0.737], [1, 0.3, 0.606, 0.381], [0.085, 7.698, 0.184, 0.052], [1.0, 0.2, 2.081, 1.368, 0.2])
const FUR_LOOK = fit([0.146, 0.188, 0.189, 1.521], [0.695, 0.686, 0.333, 0.675], [1, 0.3, 1.567, 0.001], [0.3, 2.177, 0.19, 0.581], [1.0, 1.7, 0.86, 0.951, 0.271])

/** 单摆：每秒摆几下、阻尼。步长变化时也稳 */
class Pendulum {
  private x = 0
  private v = 0
  private w: number
  constructor(hz: number, private damping: number) {
    this.w = hz * 2 * Math.PI
  }
  reset() {
    this.x = this.v = 0
  }
  step(dt: number, push: number, limit: number) {
    const steps = Math.max(1, Math.ceil(dt * 120))
    const h = dt / steps
    for (let i = 0; i < steps; i++) {
      this.v = (this.v + (push - this.w * this.w * this.x) * h) / (1 + 2 * this.damping * this.w * h)
      this.x += this.v * h
    }
    // 越到边上越推不动
    return limit * Math.tanh(this.x / limit)
  }
}

/** 依次给出影厅版、特写版，不要的跳过。后台线程开不起来（很旧的浏览器）就在主线程解 */
async function* memberStages(base: boolean, full: boolean): AsyncGenerator<MemberData> {
  const urls: MemberRequest = [new URL(mediaUrl('models/memberd-base.bin'), document.baseURI).href, full ? new URL(mediaUrl('models/memberd-full.bin'), document.baseURI).href : null, base]
  let worker: Worker
  try {
    worker = new Worker(new URL('./memberdWorker.ts', import.meta.url), { type: 'module' })
  } catch {
    yield* decodeMember(...urls)
    return
  }
  const inbox: MemberMessage[] = []
  let wake = () => {}
  let broken = false
  worker.onmessage = ({ data }: MessageEvent<MemberMessage>) => {
    inbox.push(data)
    wake()
  }
  worker.onerror = (event) => {
    event.preventDefault()
    broken = true
    wake()
  }
  worker.postMessage(urls)
  let received = 0
  try {
    for (;;) {
      if (!inbox.length && !broken) await new Promise<void>((resolve) => { wake = resolve })
      const message = inbox.shift()
      if (!message) {
        if (!broken) continue
        if (received) throw new Error('后台线程中断')
        yield* decodeMember(...urls)
        return
      }
      if ('error' in message) throw new Error(message.error)
      if ('done' in message) return
      received++
      yield message.data
    }
  } finally {
    worker.terminate()
  }
}
