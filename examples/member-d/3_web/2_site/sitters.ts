// 摄影棚里的主角：成员D 和导演羊。拖动、缩放、灯和地面是同一套（studio.ts），各自的取景尺寸、棚灯颜色和能点的东西写在这里。
import * as THREE from 'three'
import type { Lamb, LambLights } from './lamb'
import type { LightRig, MemberD } from './memberd'
import { MOODS } from './memberdActs'

/** 取景尺寸，都用模型自己的单位 */
export interface Shape {
  /** 脚底的高度 */
  floor: number
  /** 画面上下能看到多高：全身、脸；竖屏按宽度装，w 是要装下的宽度 */
  full: number; fullW: number
  face: number; faceW: number
  /** 从屏幕按钮互动时拉到多近 */
  near: number; nearW: number
  /** 全身时镜头对着的高度、拉近后对着的高度、头顶 */
  fullY: number; faceY: number; top: number
  /** 绕哪条竖轴转（x、z）：全身时在身体中间，拉近后在头中间，脸不会转出画面 */
  fullAxis: [number, number]; faceAxis: [number, number]
  /** 手离转轴多远：全身、脸。拖动时像是按在身上转 */
  grip: [number, number]
}

export interface SitterView {
  camera: THREE.PerspectiveCamera
  height: number
  now: number
  /** 这一帧转过的弧度、转得多快（弧度每秒） */
  turn: number
  speed: number
  /** 看着世界里的哪一点 */
  look: THREE.Vector3
  /** 棚灯，以及正面的灯、身后的轮廓光各亮几成 */
  lights: LightRig
  front: number
  rim: number
  /** 画面底边的高度 */
  bottom: number
  /** 光标指着的方向、上一帧光标的位置按现在的镜头算出来的方向；没有鼠标或正在拖是 null */
  ray: THREE.Ray | null
  swept: THREE.Ray
  still: boolean
}

export type Act = 'shades' | 'mood' | 'pet'

export interface Sitter {
  readonly kind: 'member' | 'lamb'
  readonly group: THREE.Object3D
  readonly floor: { value: THREE.Texture | null }
  readonly shape: Shape
  /** 说话的气泡在哪：头顶上面，世界坐标 */
  above(out: THREE.Vector3): THREE.Vector3
  /** 先下的那版到了没有、细的那版到了没有、没下来 */
  readonly level: 'none' | 'base' | 'full'
  readonly failed: boolean
  reset(): void
  degrade(): boolean
  /** 射线指着能点的什么。reach：手指粗，多远（模型单位）也算点到 */
  touch(ray: THREE.Ray, reach: number): Act | null
  label(act: Act): string
  act(act: Act): void
  update(dt: number, view: SitterView): void
}

/** 皮草最高到这里，画面底边比它高就不画皮草 */
const FUR_TOP = 0.35

export class MemberSitter implements Sitter {
  readonly kind = 'member'
  readonly shape: Shape = {
    floor: -0.4906, full: 1.22, fullW: 0.68, face: 0.17, faceW: 0.15, near: 0.39, nearW: 0.2,
    fullY: -0.03, faceY: 0.366, top: 0.5, fullAxis: [0, -0.02], faceAxis: [0, -0.1], grip: [0.2, 0.09],
  }
  constructor(private member: MemberD) {}
  get group() { return this.member.group }
  get floor() { return this.member.floor }
  get level() { return this.member.level }
  get failed() { return this.member.state === 'failed' }
  reset() { this.member.reset() }
  degrade() { return this.member.degrade() }
  touch(ray: THREE.Ray, reach: number) {
    const on = this.member.touch(ray, reach)
    return on === 'face' ? 'mood' : on
  }
  label(act: Act) {
    return act === 'shades' ? (this.member.shades.on ? '推回头顶' : '戴上墨镜') : '换个表情'
  }
  act(act: Act) {
    if (act === 'shades') this.member.toggleShades()
    else this.member.setMood()
  }
  /** 屏幕按钮上写的现在的样子 */
  above(out: THREE.Vector3) { return this.member.group.localToWorld(out.set(0, 0.52, -0.1)) }
  get status() { return { shades: this.member.shades.on, mood: MOODS[this.member.mood].name } }
  update(dt: number, { camera, height, turn, speed, look, lights, bottom, ray, swept, still }: SitterView) {
    this.member.point(ray, swept)
    this.member.update(dt, { camera, height, turn, speed, look, lights, fur: bottom < FUR_TOP, still, loose: true })
  }
}

/** 羊的棚灯：方向和成员D 的一样，颜色按浅粉色的毛调过——主光、侧面补光、身后右暖左冷两盏轮廓光、低处补光 */
const LAMB_COLORS = [[2.75, 2.5, 2.26], [0.4, 0.44, 0.52], [3.6, 2.8, 2.2], [1.9, 2.0, 2.4], [0.3, 0.27, 0.25]]

export class LambSitter implements Sitter {
  readonly kind = 'lamb'
  readonly shape: Shape = {
    floor: 0, full: 1.34, fullW: 1.02, face: 0.42, faceW: 0.36, near: 0.6, nearW: 0.5,
    fullY: 0.48, faceY: 0.84, top: 1.08, fullAxis: [0.02, 0], faceAxis: [0.08, 0.19], grip: [0.26, 0.16],
  }
  private lights: LambLights = { dir: [], color: LAMB_COLORS.map(() => new THREE.Vector3()), ambient: new THREE.Vector3() }
  private raycaster = new THREE.Raycaster()
  constructor(private lamb: Lamb) {}
  get group() { return this.lamb.model }
  get floor() { return this.lamb.floor }
  get level() { return !this.lamb.ready ? 'none' : this.lamb.full === 'ready' ? 'full' : 'base' }
  get failed() { return this.lamb.failed || this.lamb.full === 'failed' }
  reset() { this.lamb.reset() }
  degrade() { return this.lamb.degrade() }
  touch(ray: THREE.Ray): Act | null {
    this.raycaster.ray.copy(ray)
    return this.raycaster.intersectObjects(this.lamb.hitboxes, false).length ? 'pet' : null
  }
  above(out: THREE.Vector3) { return this.lamb.above(out) }
  label() { return '摸摸导演羊' }
  /** 说哪一句、响一声由 app/exhibits.ts 接 */
  act() {}
  update(dt: number, { camera, height, now, look, lights, front, rim }: SitterView) {
    this.lights.dir = lights.dir
    this.lights.color.forEach((color, i) => color.fromArray(LAMB_COLORS[i]).multiplyScalar(i === 2 || i === 3 ? rim : front))
    this.lights.ambient.set(0.2, 0.192, 0.2).multiplyScalar(front * 0.94 + rim * 0.06)
    // 棚里光标多半就停在羊身上，不用再发亮提示能点
    this.lamb.update(dt, now, { camera, height, hovered: false, look, lights: this.lights })
  }
}
