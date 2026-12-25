// 成员D 的互动：换表情、戴上和推回墨镜、指着她身上哪里。都在模型坐标里算，画面由 memberdShader.ts 的 uW、uShade 带动。
import * as THREE from 'three'

const RAD = Math.PI / 180

export interface Mood {
  name: string
  /** 六个形变各用多少：抬眉、压眉、挑左眉、左嘴角、右嘴角、撇嘴（模型文件里的顺序） */
  w: [number, number, number, number, number, number]
  /** 眯眼 */
  squint: number
  /** 头：抬、转、歪（度）；眼睛不看人时偏开多少（度） */
  pitch: number; yaw: number; roll: number; away: number
}
export const MOODS: Mood[] = [
  { name: '冷淡', w: [0, 0, 0, 0, 0, 0], squint: 0, pitch: 0, yaw: 0, roll: 0, away: 0 },
  { name: '勾嘴角', w: [0, 0, 0.35, 1.5, 0.35, 0], squint: 0.22, pitch: -1.5, yaw: 0, roll: -3, away: 0 },
  { name: '挑眉', w: [0.15, 0, 1, 0, 0, 0], squint: 0, pitch: 2, yaw: 3, roll: 3.5, away: 0 },
  { name: '眯眼', w: [0, 0.55, 0, 0, 0, 0.1], squint: 0.85, pitch: -3, yaw: 0, roll: 0, away: 0 },
  { name: '不耐烦', w: [0, 0.7, 0, 0, 0, 0.9], squint: 0.3, pitch: 1.5, yaw: -7, roll: -2.5, away: -9 },
]

/** 墨镜在头顶时镜片中心的位置（y、z），着色器里也有一份 */
const REST_Y = 0.4762, REST_Z = -0.0835
/** 从头顶到鼻梁：抬起、绕过刘海、落下。每个点是上移、前移、往下翻的角度。镜片离刘海最近 2 厘米 */
const PATH = new THREE.CatmullRomCurve3([
  new THREE.Vector3(0, 0, 0),
  new THREE.Vector3(0.03, 0.018, -6 * RAD),
  new THREE.Vector3(-0.03, 0.0795, 28 * RAD),
  new THREE.Vector3(-0.081, 0.071, 46 * RAD),
  new THREE.Vector3(-0.1042, 0.0369, 53 * RAD),
], false, 'catmullrom', 0.5)
/** 走完一趟几秒 */
const TRIP = 1.25

export class Shades {
  /** 要戴上还是推回去 */
  on = false
  /** 0 在头顶，1 在鼻梁上 */
  at = 0
  private spot = new THREE.Vector3()

  reset() {
    this.on = false
    this.at = 0
  }

  /** 返回这一帧刚好戴稳了没有 */
  update(dt: number, still: boolean, out: THREE.Vector4) {
    const goal = this.on ? 1 : 0
    const before = this.at
    const pace = dt / (still ? 0.15 : TRIP)
    this.at = before + THREE.MathUtils.clamp(goal - before, -pace, pace)
    const e = this.at * this.at * (3 - 2 * this.at)
    PATH.getPoint(e, this.spot)
    out.set(this.spot.z, this.spot.x, this.spot.y, THREE.MathUtils.smoothstep(e, 0.7, 1))
    return before < 1 && this.at === 1
  }

  /** 镜片中心现在在哪（头不转时的模型坐标） */
  center(out: THREE.Vector3) {
    return out.set(0, REST_Y + this.spot.x, REST_Z + this.spot.y)
  }
}

const skull = new THREE.Sphere(new THREE.Vector3(0, 0.395, -0.115), 0.07)
/** 脸：前面这半个椭球，从下巴到眉毛、两边到颧骨。刘海和耳坠留给拨头发 */
const FACE = new THREE.Vector3(0, 0.36, -0.093), FACE_R = new THREE.Vector3(0.043, 0.049, 0.058)
const unit = new THREE.Sphere(new THREE.Vector3(), 1)
const a = new THREE.Vector3(), b = new THREE.Vector3(), local = new THREE.Ray()

/** ray：头不转时的模型坐标；reach：手指粗，墨镜周围多远也算。返回指着墨镜、脸，还是都不是 */
export function touchHead(ray: THREE.Ray, shades: Shades, reach: number): 'shades' | 'face' | null {
  const behind = ray.intersectSphere(skull, a) ? a.distanceTo(ray.origin) : Infinity
  shades.center(a)
  // 戴在脸上时放宽得少一点，留出地方点脸
  const radius = Math.max(0.0155, Math.min(reach, shades.on ? 0.02 : 0.04))
  for (const x of [-0.034, -0.017, 0, 0.017, 0.034]) {
    b.set(x, a.y, a.z)
    const along = b.dot(ray.direction) - ray.origin.dot(ray.direction)
    if (along > 0 && along < behind + 0.035 && ray.distanceSqToPoint(b) < radius ** 2) return 'shades'
  }
  local.origin.copy(ray.origin).sub(FACE).divide(FACE_R)
  local.direction.copy(ray.direction).divide(FACE_R).normalize()
  if (!local.intersectSphere(unit, b)) return null
  return b.z > 0.35 ? 'face' : null
}
