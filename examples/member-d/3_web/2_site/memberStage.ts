// 成员D 坐在影厅舞台上：放在哪、灯怎么打、什么时候画、怎么点到。模型和摄影棚（studio.ts）共用一个，进棚时借走，出来时坐回来。
import * as THREE from 'three'
import { prefersReducedMotion } from '../modules/util'
import { screenLamp, shared } from './light'
import { MEMBER, SOLE, memberLight } from './memberLight'
import { lightDirection, newRig, type MemberD } from './memberd'

const FILL = lightDirection(-48, 12), LOW = lightDirection(-6, -16)

export class MemberStage {
  /** 座位：位置、朝向、大小 */
  readonly group = new THREE.Group()
  /** 脸的位置，点她时镜头推到这里 */
  readonly face = new THREE.Vector3()
  readonly hitboxes: THREE.Mesh[]
  private lights = newRig()
  private spot = 0
  private hover = 0
  private frustum = new THREE.Frustum()
  private matrix = new THREE.Matrix4()
  private bounds = new THREE.Sphere()
  private look = new THREE.Vector3()
  private beam = new THREE.Vector3()

  constructor(readonly member: MemberD) {
    const { group } = this
    group.name = 'MemberStage'
    group.position.copy(MEMBER.position)
    group.position.y -= SOLE * MEMBER.scale
    group.rotation.y = MEMBER.turn
    group.scale.setScalar(MEMBER.scale)
    const unseen = new THREE.MeshBasicMaterial({ visible: false })
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.78, 0.5), unseen)
    body.position.set(0, -0.1, -0.02)
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.115, 10, 8), unseen)
    head.position.set(0, 0.38, -0.11)
    this.hitboxes = [body, head]
    group.add(body, head)
    group.updateMatrixWorld()
    group.localToWorld(this.face.set(0, 0.36, -0.06))
    this.bounds.set(group.localToWorld(new THREE.Vector3(0, 0, 0)), 0.75 * MEMBER.scale)
    memberLight.uFloor = member.floor
    const { dir } = this.lights
    dir[0].copy(memberLight.uMemberKeyDir.value)
    dir[2].copy(memberLight.uMemberRimDir.value)
    dir[4].copy(LOW)
    this.sit()
  }

  /** 坐回舞台 */
  sit() {
    this.group.add(this.member.group)
    this.member.group.position.set(0, 0, 0)
  }

  /** 模型到了、人也在座位上 */
  get ready() {
    return this.member.level !== 'none' && this.member.group.parent === this.group
  }

  /** spot：追光要不要亮；ray：光标指着的方向，她会往那边看 */
  update(dt: number, camera: THREE.PerspectiveCamera, height: number, { hovered, spot, ray }: { hovered: boolean; spot: boolean; ray: THREE.Ray | null }) {
    const { member, lights } = this
    const ease = (rate: number) => 1 - Math.exp(-dt * rate)
    const level = memberLight.uMemberSpot.value
    if (!this.ready) return
    // 放片时追光跟着场灯一起压暗
    const goal = spot ? 1 - 0.9 * shared.uScreenDimWave.value : 0
    this.spot += (goal - this.spot) * ease(goal ? 2.6 : 6)
    this.hover += ((hovered ? 1 : 0) - this.hover) * ease(8)
    level.set(this.spot, Math.min(1, level.y + dt * 2))
    this.frustum.setFromProjectionMatrix(this.matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse))
    member.group.visible = this.frustum.intersectsSphere(this.bounds)
    if (!member.group.visible) return

    const { dir, color, ambient } = lights
    const on = this.spot
    color[0].set(1.0, 0.92, 0.85).multiplyScalar((2.05 + 0.45 * this.hover) * on)
    color[2].set(1.0, 0.8, 0.66).multiplyScalar((2.3 + 1.2 * this.hover) * on)
    color[4].set(1.0, 0.86, 0.72).multiplyScalar(0.5 * on)
    // 银幕在她身后上方：片子的颜色勾在头发和肩膀上
    screenLamp(this.bounds.center, dir[3], color[3])
    color[3].multiplyScalar(1.5)
    // 侧面补光；手电照过来时并进这一盏
    color[1].set(0.8, 0.88, 1.0).multiplyScalar(0.6 * on)
    dir[1].copy(FILL)
    const torch = this.torch()
    if (torch > 0.001) {
      dir[1].multiplyScalar(0.5 * on + 0.001).addScaledVector(this.beam, -torch * 2.4).normalize()
      color[1].x += 2.4 * torch
      color[1].y += 2.16 * torch
      color[1].z += 1.73 * torch
    }
    const house = THREE.MathUtils.lerp(0.05, 0.55, 1 - shared.uHouseDim.value) * (1 - 0.7 * shared.uScreenDimWave.value)
    ambient.set(1.0, 0.8, 0.62).multiplyScalar(house).addScaledVector(shared.uFilmAverage.value, 0.12)
    ambient.x += 0.62 * on
    ambient.y += 0.59 * on
    ambient.z += 0.57 * on
    lights.glint = Math.min(1, on + torch)

    // 灰模透视（G）：扫光扫过她的位置以前是素模
    const real = THREE.MathUtils.smoothstep(MEMBER.position.z - shared.uSweepZ.value, -0.62, 0.72)
    member.uniforms.uClay.value = shared.uSweepActive.value * (1 - real)

    this.look.setFromMatrixPosition(camera.matrixWorld)
    if (ray) this.look.copy(ray.origin).addScaledVector(ray.direction, ray.origin.distanceTo(this.face) * 0.55)
    member.update(dt, { camera, height, turn: 0, speed: 0, look: this.look, lights, fur: true, still: prefersReducedMotion(), loose: false })
  }

  /** 手电照到她几成，方向记在 beam。算法和 light.ts 里的手电一样 */
  private torch() {
    if (shared.uTorchOn.value < 0.001) return 0
    const far = this.beam.copy(this.bounds.center).sub(shared.uTorchPos.value).length()
    const cone = this.beam.divideScalar(far).dot(shared.uTorchDir.value)
    const outer = THREE.MathUtils.smoothstep(cone, 0.952, 0.992), core = THREE.MathUtils.smoothstep(cone, 0.988, 0.999)
    return (outer * 0.85 + core * 0.6) / (1 + far * far * 0.015) * shared.uTorchOn.value
  }
}
