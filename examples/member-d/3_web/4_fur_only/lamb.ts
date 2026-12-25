// 导演羊。约 17 万根毛抽自 Blender 里的 127 万根，梳顺以后逐根画；数据由 blender/lamb/build_lamb.py 生成。
// 平时坐在影厅舞台上；点它进摄影棚（studio.ts）时整只借过去，出来再坐回来。
// 先下 lamb-base.bin（本体和六分之一的毛，坐在座位上够看），凑近、进摄影棚或屏幕很清晰时再补 lamb-full.bin。
import * as THREE from 'three'
import { loadPacked } from '../modules/loadPacked'
import { mediaUrl } from '../modules/mediaUrl'
import { prefersReducedMotion } from '../modules/util'
import { screenLamp, shared } from './light'
import { LAMB, lambLight } from './lambLight'
import { eyeMaterial, hairMaterial, lambUniforms as u, skinMaterial } from './lambMaterial'
import { lightRing } from './memberdShader'

/** 在文件里的位置、数量、分量数、位数 */
type Slot = [at: number, count: number, width: number, bits: 8 | 16]
type Hair = Record<'root' | 'step' | 'v0' | 'v1' | 'sky' | 'col' | 'nr' | 'w', Slot>
interface BaseMeta {
  lo: number[]; step: number; pivot: number[]; shade: Slot; shadeSize: number
  hair: Record<string, Hair & { points: number; tiers: number[] }>
  skin: Record<'pos' | 'idx' | 'nr' | 'col' | 'v0' | 'v1' | 'sky' | 'w', Slot>
  eyes: { center: number[]; axis: number[]; up: number[]; pos: Slot; uv: Slot; idx: Slot }[]
}

const breathe = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

/** 重新生成 lamb-*.bin 后加一：文件名不变，访客浏览器里可能还留着旧的，新代码读旧数据会错乱 */
const DATA_VERSION = 2

async function open<T>(name: string) {
  const data = await loadPacked(mediaUrl(`models/${name}.bin?v=${DATA_VERSION}`), 'LAMB')
  const size = new DataView(data).getUint32(4, true)
  return { meta: JSON.parse(new TextDecoder().decode(new Uint8Array(data, 8, size))) as T, bytes: new Uint8Array(data, 8 + size) }
}

/** 每个分量单独一段，存的是和上一个的差（见 pack.py 的 Bin）。解到 out 的第 first 个起，每个占 stride 格 */
function unpack(bytes: Uint8Array, [at, count, width, bits]: Slot, out: Uint8Array | Int8Array | Uint16Array, stride = width, first = 0) {
  for (let c = 0; c < width; c++) {
    let v = 0
    const high = at
    if (bits === 16) at += count
    for (let i = 0, o = first * stride + c; i < count; i++, o += stride) {
      v += bits === 16 ? (bytes[high + i] << 8) | bytes[at + i] : bytes[at + i]
      out[o] = v
    }
    at += count
  }
  return out
}

interface Coat {
  geometry: THREE.InstancedBufferGeometry
  points: number
  tiers: number[]
  at: THREE.InstancedInterleavedBuffer
  parts: Record<(typeof PARTS)[number], THREE.InstancedBufferAttribute>
}
/** 每根毛除了形状以外的数据。天光（毛根、毛尖）放在 col 和 w 空着的第四格：显卡一次最多取 16 样 */
const PARTS = ['v0', 'v1', 'col', 'nr', 'w'] as const

/** 照着羊的光：最多五盏（第 0 盏是主光，第 3 盏在眼睛里也留反光）和不分方向的底光 */
export interface LambLights { dir: THREE.Vector3[]; color: THREE.Vector3[]; ambient: THREE.Vector3 }

export interface LambView {
  camera: THREE.PerspectiveCamera
  /** 画布有多高（物理像素） */
  height: number
  hovered: boolean
  /** 羊会偏头看世界里的这一点；null 是不看 */
  look: THREE.Vector3 | null
  /** 摄影棚的灯；在影厅里不给，用舞台上的追光和银幕 */
  lights: LambLights | null
}

/** 自己的坐标里：身体中间、头中间、说话气泡的位置（帽子上面） */
const MIDDLE = new THREE.Vector3(0.03, 0.52, 0), HEAD = new THREE.Vector3(0.08, 0.8, 0.16), ABOVE = new THREE.Vector3(0.09, 1.09, 0.08)
/** 贴着身体的 12 个椭球，算光标指没指着羊：中心、三个半径、朝向（四元数） */
const BODY = [
  [-0.136, 0.038, -0.003, 0.167, 0.050, 0.037, -0.03, 0.92, 0.03, -0.40],
  [0.056, 0.080, 0.159, 0.137, 0.124, 0.121, 0.05, -0.27, 0.70, -0.66],
  [0.045, 0.319, 0.157, 0.148, 0.139, 0.129, 0.73, 0.66, 0.07, -0.16],
  [0.032, 0.862, 0.217, 0.148, 0.144, 0.111, -0.42, 0.37, 0.83, 0.01],
  [0.037, 0.417, -0.007, 0.145, 0.132, 0.115, 0.61, 0.71, 0.16, -0.30],
  [-0.036, 0.168, -0.078, 0.139, 0.130, 0.079, 0.34, 0.61, -0.39, -0.60],
  [0.134, 0.827, 0.175, 0.141, 0.131, 0.097, -0.49, 0.07, 0.87, -0.02],
  [0.125, 0.136, -0.014, 0.144, 0.134, 0.085, 0.69, 0.52, -0.36, -0.36],
  [0.096, 0.272, -0.150, 0.143, 0.126, 0.056, 0.01, -0.33, 0.69, 0.64],
  [0.075, 0.062, -0.205, 0.151, 0.123, 0.101, 0.32, 0.68, -0.50, 0.42],
  [-0.011, 0.555, 0.162, 0.151, 0.135, 0.083, 0.30, -0.46, -0.56, 0.62],
  [0.081, 0.595, 0.140, 0.161, 0.142, 0.077, 0.49, -0.43, -0.43, 0.63],
]
/** 头最多偏多少；看的地方超出太多就转回来 */
const YAW = 0.34, PITCH = 0.12, LOOK_LIMIT = 1.25
// 新台词里若有字库没有的字，要跑 tools/subset_serif.py（见 README）
const LINES = ['“灯光可以，不要动。”', '“卡！这条过了，再来一条。”', '“表情到位，准备下一个镜头。”']
const LATE_LINES = ['“午夜场，导演亲自坐镇。”', '“夜戏还没拍完，导演不睡。”']

export class Lamb {
  /** 舞台上的座位 */
  readonly group = new THREE.Group()
  /** 羊本身，进摄影棚时借走 */
  readonly model = new THREE.Group()
  /** 点它时镜头朝这里推 */
  readonly face = new THREE.Vector3()
  /** 在舞台上说话时气泡的位置 */
  readonly anchor = new THREE.Vector3()
  readonly hitboxes: THREE.Mesh[]
  /** 脚下的影子图，摄影棚的地面用 */
  readonly floor = { value: null as THREE.Texture | null }
  ready = false
  failed = false
  /** 细毛下来没有 */
  full: 'none' | 'loading' | 'ready' | 'failed' = 'none'
  private coats: Coat[] = []
  private quality = 1
  private lineIdx = 0
  private hover = 0
  private perk = 0
  private blink = 0
  private blinkIn = 2.4
  private twitchIn = 5
  private twitch = new THREE.Vector2()
  private gaze = new THREE.Vector2()
  private following = true
  private euler = new THREE.Euler(0, 0, 0, 'YXZ')
  private quat = new THREE.Quaternion()
  private back = new THREE.Quaternion()
  private local = new THREE.Vector3()
  private middle = new THREE.Vector3()
  private frustum = new THREE.Frustum()
  private matrix = new THREE.Matrix4()
  private bounds = new THREE.Sphere()

  /** light：手机，最多画一半的毛、没有多重采样 */
  constructor(private light: boolean) {
    this.group.name = 'Lamb'
    this.group.position.copy(LAMB.position)
    this.group.rotation.y = LAMB.turn
    this.group.scale.setScalar(LAMB.scale)
    const unseen = new THREE.MeshBasicMaterial({ visible: false })
    const ball = new THREE.SphereGeometry(1, 14, 10)
    this.hitboxes = BODY.map((e) => {
      const mesh = new THREE.Mesh(ball, unseen)
      mesh.position.fromArray(e)
      mesh.scale.fromArray(e, 3)
      mesh.quaternion.fromArray(e, 6).normalize()
      return mesh
    })
    this.model.add(...this.hitboxes)
    this.group.add(this.model)
    this.group.updateMatrixWorld(true)
    this.group.localToWorld(this.face.copy(HEAD))
    this.group.localToWorld(this.anchor.copy(ABOVE))
  }

  /** 坐回舞台 */
  sit() {
    this.group.add(this.model)
    this.model.position.set(0, 0, 0)
    this.group.updateMatrixWorld(true)
  }

  /** 在台上，没被借去摄影棚 */
  get onStage() {
    return this.model.parent === this.group
  }

  /** 气泡现在该在哪 */
  above(out: THREE.Vector3) {
    return this.model.localToWorld(out.copy(ABOVE))
  }

  /** prepare：放进场景前先编译着色器，免得露面那一帧卡住 */
  async load(prepare?: (object: THREE.Object3D) => Promise<unknown>) {
    try {
      const textures = new THREE.TextureLoader()
      const [{ meta, bytes }, floor, ...maps] = await Promise.all([
        open<BaseMeta>('lamb-base'),
        textures.loadAsync(mediaUrl('models/lamb_floor.webp')),
        ...[0, 1].map((i) => textures.loadAsync(mediaUrl(`models/lamb_eye${i}.webp`))),
      ])
      floor.flipY = false
      floor.generateMipmaps = false
      floor.minFilter = THREE.LinearFilter
      u.uLo.value.fromArray(meta.lo)
      u.uStep.value = meta.step
      u.uPivot.value.fromArray(meta.pivot)
      const model = new THREE.Group()
      const add = (geometry: THREE.BufferGeometry, material: THREE.Material) => {
        // 顶点存的是整数格，three 自己算不出范围
        geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.5, 0), 0.85)
        const mesh = new THREE.Mesh(geometry, material)
        model.add(mesh)
      }
      add(this.buildSkin(meta.skin, bytes), skinMaterial())
      meta.eyes.forEach((eye, i) => {
        const map = maps[i]
        map.anisotropy = 4
        u.uEyePos.value[i].fromArray(eye.center)
        u.uEyeAxis.value[i].fromArray(eye.axis)
        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute('position', new THREE.BufferAttribute(unpack(bytes, eye.pos, new Uint16Array(eye.pos[1] * 4), 4), 4))
        geometry.setAttribute('uv', new THREE.BufferAttribute(unpack(bytes, eye.uv, new Uint16Array(eye.uv[1] * 2)), 2, true))
        geometry.setIndex(new THREE.BufferAttribute(unpack(bytes, eye.idx, new Uint16Array(eye.idx[1] * 3)), 1))
        add(geometry, eyeMaterial(map, u.uEyePos.value[i], new THREE.Vector3().fromArray(eye.up)))
      })
      await breathe()
      for (const hair of Object.values(meta.hair)) {
        const coat = this.buildCoat(hair)
        this.fill(coat, hair, bytes, 0)
        add(coat.geometry, hairMaterial(hair.points, !this.light, hair.points !== meta.hair.s.points ? 0 : this.light ? 0.2 : 0.4))
        this.coats.push(coat)
      }
      const shade = new THREE.DataTexture(unpack(bytes, meta.shade, new Uint8Array(meta.shade[1] * 4)) as Uint8Array<ArrayBuffer>, meta.shadeSize, meta.shadeSize)
      shade.magFilter = shade.minFilter = THREE.LinearFilter
      shade.needsUpdate = true
      await prepare?.(model)
      lambLight.uLambShade.value = shade
      this.floor.value = floor
      this.model.add(model)
      this.ready = true
    } catch (err) {
      this.failed = true
      console.warn('[Lamb] 导演羊加载失败', err)
    }
  }

  private buildSkin(slots: BaseMeta['skin'], bytes: Uint8Array) {
    const n = slots.pos[1]
    const geometry = new THREE.BufferGeometry()
    geometry.setIndex(new THREE.BufferAttribute(unpack(bytes, slots.idx, new Uint16Array(slots.idx[1] * 3)), 1))
    geometry.setAttribute('position', new THREE.BufferAttribute(unpack(bytes, slots.pos, new Uint16Array(n * 4), 4), 4))
    geometry.setAttribute('nr', new THREE.BufferAttribute(unpack(bytes, slots.nr, new Int8Array(n * 4)), 4, true))
    for (const key of ['col', 'v0', 'v1', 'w'] as const) geometry.setAttribute(key, new THREE.BufferAttribute(unpack(bytes, slots[key], new Uint8Array(n * 4)), 4, true))
    // 显卡按 4 字节对齐取数，一个分量也占 4 格
    geometry.setAttribute('sky', new THREE.BufferAttribute(unpack(bytes, slots.sky, new Uint8Array(n * 4), 4), 4, true))
    return geometry
  }

  private buildCoat({ points, tiers }: { points: number; tiers: number[] }): Coat {
    const total = tiers[tiers.length - 1]
    const geometry = new THREE.InstancedBufferGeometry()
    const ribbon: number[] = []
    const index: number[] = []
    for (let j = 0; j < points; j++) {
      ribbon.push(-1, j, 0, 1, j, 0)
      if (j) index.push(2 * j - 2, 2 * j - 1, 2 * j, 2 * j - 1, 2 * j + 1, 2 * j)
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ribbon), 3))
    geometry.setIndex(index)
    const at = new THREE.InstancedInterleavedBuffer(new Uint16Array(total * points * 4), points * 4)
    for (let j = 0; j < points; j++) geometry.setAttribute(`a${j}`, new THREE.InterleavedBufferAttribute(at, 4, j * 4))
    const bytes4 = (signed = false) => new THREE.InstancedBufferAttribute(new (signed ? Int8Array : Uint8Array)(total * 4), 4, true)
    const parts = { v0: bytes4(), v1: bytes4(), col: bytes4(), nr: bytes4(true), w: bytes4() }
    for (const [key, attribute] of Object.entries(parts)) geometry.setAttribute(key, attribute)
    geometry.instanceCount = 0
    return { geometry, points, tiers, at, parts }
  }

  /** 把一批毛写进显存数组里从第 first 根起的位置 */
  private fill({ points, at, parts }: Coat, hair: Hair, bytes: Uint8Array, first: number) {
    const n = hair.root[1]
    const out = at.array as Uint16Array
    const stride = points * 4
    unpack(bytes, hair.root, out, stride, first)
    const step = unpack(bytes, hair.step, new Int8Array(n * hair.step[2]))
    for (let i = 0, o = first * stride, s = 0; i < n; i++, o += stride) {
      for (let j = 4; j < stride; j += 4, s += 3) for (let c = 0; c < 3; c++) out[o + j + c] = out[o + j - 4 + c] + step[s + c]
    }
    at.addUpdateRange(first * stride, n * stride)
    at.needsUpdate = true
    for (const key of PARTS) {
      unpack(bytes, hair[key], parts[key].array as Uint8Array, 4, first)
      parts[key].addUpdateRange(first * 4, n * 4)
      parts[key].needsUpdate = true
    }
    const sky = unpack(bytes, hair.sky, new Uint8Array(n * 2))
    for (let i = 0, o = first * 4 + 3; i < n; i++, o += 4) {
      parts.col.array[o] = sky[2 * i]
      parts.w.array[o] = sky[2 * i + 1]
    }
  }

  /** 补下细毛，重复调用没关系；上次没下来的会再试 */
  async loadFull() {
    if (!this.ready || this.full === 'loading' || this.full === 'ready') return
    this.full = 'loading'
    try {
      const { meta, bytes } = await open<Record<string, Hair>>('lamb-full')
      for (const [i, hair] of Object.values(meta).entries()) {
        await breathe()
        this.fill(this.coats[i], hair, bytes, this.coats[i].tiers[0])
      }
      this.full = 'ready'
    } catch (err) {
      // 先用粗的那批，下次进摄影棚再试
      this.full = 'failed'
      console.warn('[Lamb] 细毛没下全，先用粗的', err)
    }
  }

  /** 追光现在多亮（0–1） */
  get brightness() {
    return lambLight.uSpot.value
  }

  /** 摸一下：抖耳朵、眨眼，说一句 */
  pet(late: boolean) {
    this.react()
    const lines = late ? LATE_LINES : LINES
    return lines[this.lineIdx++ % lines.length]
  }

  react() {
    this.perk = 1.6
    this.blink = 1
  }

  /** 换场景时调用：神态和毛量回到原样 */
  reset() {
    this.gaze.set(0, 0)
    this.twitch.set(0, 0)
    this.following = true
    this.quality = 1
    this.hover = this.perk = this.blink = 0
  }

  /** 显卡跟不上：再少画一些毛。返回真的少画了没有 */
  degrade() {
    if (!this.ready || this.quality < 0.36) return false
    this.quality *= 0.7
    return true
  }

  /** 按羊在画面里有多高决定画几成毛、画多粗 */
  private pickTier({ camera, height }: LambView) {
    const scale = this.model.matrixWorld.getMaxScaleOnAxis()
    this.model.localToWorld(this.middle.copy(MIDDLE))
    if (this.onStage) {
      this.frustum.setFromProjectionMatrix(this.matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse))
      if (!this.frustum.intersectsSphere(this.bounds.set(this.middle, 0.7 * scale))) return
    }
    const pixel = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / height
    const share = scale / (camera.position.distanceTo(this.middle) * pixel) / 620
    if (share > 0.3 && this.full === 'none') void this.loadFull()
    const { tiers } = this.coats[0]
    const total = tiers[tiers.length - 1]
    const last = this.full !== 'ready' ? 0 : this.light ? 3 : tiers.length - 1
    const want = Math.min(share * 0.9, 1) * this.quality
    let tier = 0
    while (tier < last && tiers[tier] / total < want) tier++
    for (const coat of this.coats) coat.geometry.instanceCount = coat.tiers[tier]
    u.uPixel.value = pixel
    u.uThick.value = (total / tiers[tier]) ** 0.62
    u.uDetail.value = THREE.MathUtils.smoothstep(share, 0.1, 0.6)
  }

  /** 舞台上的光：追光、轮廓光、银幕，加上场灯和银幕散开的底光 */
  private stageLights() {
    const { uKeyDir, uKeyCol, uRimDir, uRimCol, uSpot } = lambLight
    const on = uSpot.value
    const { value: dir } = u.uDir, { value: col } = u.uCol
    dir[0].copy(uKeyDir.value)
    dir[2].copy(uRimDir.value)
    col[0].setFromColor(uKeyCol.value).multiplyScalar(on)
    col[2].setFromColor(uRimCol.value).multiplyScalar(on)
    col[1].setScalar(0)
    col[4].setScalar(0)
    screenLamp(this.middle, dir[3], col[3])
    const house = THREE.MathUtils.lerp(0.03, 0.2, 1 - shared.uHouseDim.value)
    u.uAmb.value.set(0.27, 0.24, 0.235).multiplyScalar(on).addScaledVector(shared.uFilmAverage.value, 0.08)
    u.uAmb.value.x += house
    u.uAmb.value.y += house * 0.74
    u.uAmb.value.z += house * 0.5
  }

  /** 追光要不要亮。羊被借走时舞台上照旧算 */
  spotlight(dt: number, on: boolean) {
    // 放片时追光跟着场灯一起压暗
    const goal = on ? 1 - 0.9 * shared.uScreenDimWave.value : 0
    lambLight.uSpot.value += (goal - lambLight.uSpot.value) * (1 - Math.exp(-dt * (goal ? 2.6 : 6)))
  }

  update(dt: number, now: number, view: LambView) {
    if (!this.ready) return
    const { hovered, look, lights } = view
    const ease = (rate: number) => 1 - Math.exp(-dt * rate)
    this.model.updateWorldMatrix(true, false)
    this.pickTier(view)
    if (lights) {
      for (let i = 0; i < 5; i++) {
        u.uDir.value[i].copy(lights.dir[i])
        u.uCol.value[i].copy(lights.color[i])
      }
      u.uAmb.value.copy(lights.ambient)
    } else this.stageLights()
    // 遮光是按羊自己的朝向烘的：灯的方位换算过去再取
    this.back.setFromRotationMatrix(this.matrix.extractRotation(this.model.matrixWorld)).invert()
    for (let i = 0; i < 5; i++) {
      const d = this.local.copy(u.uDir.value[i]).applyQuaternion(this.back)
      lightRing(d.x, d.z, u.uVa.value[i], u.uVb.value[i])
    }
    this.hover += ((hovered ? 1 : 0) - this.hover) * ease(8)
    u.uHover.value = this.hover

    const still = prefersReducedMotion()
    this.perk = Math.max(0, this.perk - dt)
    this.blinkIn -= dt
    if (this.blinkIn < 0) {
      this.blinkIn = 2.6 + Math.random() * 3.8
      if (!still) this.blink = 1
    }
    this.blink = Math.max(0, this.blink - dt * 4.6)
    u.uBlink.value = Math.sin(this.blink * Math.PI) * 0.72

    this.twitchIn -= dt
    if (this.twitchIn < 0) {
      this.twitchIn = 4 + Math.random() * 6
      if (!still) this.twitch.setComponent(Math.random() < 0.5 ? 0 : 1, 1)
    }
    const perk = still ? 0 : Math.min(1, this.perk)
    this.twitch.x = Math.max(0, this.twitch.x - dt * 2.4)
    this.twitch.y = Math.max(0, this.twitch.y - dt * 2.4)
    const flick = (left: number, phase: number) => Math.sin(now * 24 + phase) * 0.13 * left + perk * (0.1 + 0.07 * Math.sin(now * 19 + phase))
    u.uEars.value.set(flick(this.twitch.x, 0), flick(this.twitch.y, 1.7))

    let yaw = 0, pitch = 0
    if (look && !still) {
      this.model.worldToLocal(this.local.copy(look)).sub(HEAD)
      yaw = Math.atan2(this.local.x, this.local.z)
      pitch = Math.atan2(this.local.y, Math.hypot(this.local.x, this.local.z))
      // 快到边上时留一点余量，不会在临界角来回犹豫
      this.following = Math.abs(yaw) < LOOK_LIMIT * (this.following ? 1.12 : 0.94)
      if (!this.following) yaw = pitch = 0
    }
    this.gaze.x += (THREE.MathUtils.clamp(yaw * 0.5, -YAW, YAW) - this.gaze.x) * ease(2.8)
    this.gaze.y += (THREE.MathUtils.clamp(pitch * 0.45, -PITCH, PITCH) - this.gaze.y) * ease(2.8)
    const idle = still ? 0 : 1
    this.euler.set(Math.sin(now * 0.9) * 0.008 * idle - this.gaze.y - perk * 0.035, Math.sin(now * 0.43) * 0.03 * idle + this.gaze.x, Math.sin(now * 0.31) * 0.01 * idle)
    this.quat.setFromEuler(this.euler)
    u.uHead.value.set(this.quat.x, this.quat.y, this.quat.z, this.quat.w)
    u.uBreath.value = Math.sin(now * 1.7) * 0.0022 * idle
  }
}
