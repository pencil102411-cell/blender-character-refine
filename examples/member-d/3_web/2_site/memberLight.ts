// 成员D 在影厅舞台上的座位和打给她的两盏灯。舞台木板（model.ts）和她自己（memberStage.ts）共用这一份。
import * as THREE from 'three'
import { FLOOR_SHADE } from './memberdShader'

/** 站位：和左边的导演羊对称，朝中线偏一点。模型原点在胸口，鞋底在 -0.4906 */
export const MEMBER = { position: new THREE.Vector3(4.9, 0.552, 1.5), turn: THREE.MathUtils.degToRad(-12), scale: 1.45 }
export const SOLE = -0.4906

const place = new THREE.Matrix4().compose(
  new THREE.Vector3(MEMBER.position.x, MEMBER.position.y - SOLE * MEMBER.scale, MEMBER.position.z),
  new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), MEMBER.turn),
  new THREE.Vector3().setScalar(MEMBER.scale),
)
const local = (dir: THREE.Vector3) => dir.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), -MEMBER.turn)
/** 追光：右前上方的暖白光，比羊那盏低一点，刘海的影子才不会盖住眼睛；轮廓光：左后上方 */
const KEY = new THREE.Vector3(1.75, 2.7, 3.1).normalize()
const RIM = new THREE.Vector3(-1.9, 2.5, -2.0).normalize()

export const memberLight = {
  uMemberKeyDir: { value: KEY },
  uMemberKeyCol: { value: new THREE.Vector3(1.0, 0.9, 0.8).multiplyScalar(2.35) },
  uMemberRimDir: { value: RIM },
  uMemberRimCol: { value: new THREE.Vector3(1.0, 0.84, 0.7).multiplyScalar(2.0) },
  /** 灯开多亮；她在不在台上（脚下的接触阴影） */
  uMemberSpot: { value: new THREE.Vector2() },
  uMemberFrom: { value: place.clone().invert() },
  uMemberKeyIn: { value: local(KEY) },
  uMemberRimIn: { value: local(RIM) },
  /** 影子图（memberd_floor.webp） */
  uFloor: { value: null as THREE.Texture | null },
}

/** 舞台木板用：把她的光斑、影子和脚下的接触阴影加到已经算好的木板颜色上 */
export const STAGE_MEMBER = /* glsl */ `
uniform vec3 uMemberKeyDir; uniform vec3 uMemberKeyCol; uniform vec3 uMemberRimDir; uniform vec3 uMemberRimCol;
uniform vec3 uMemberKeyIn; uniform vec3 uMemberRimIn; uniform vec2 uMemberSpot; uniform mat4 uMemberFrom;
${FLOOR_SHADE}
vec3 memberSpot(vec3 color, vec3 wood, vec3 p, vec3 n, vec3 view, float top) {
  vec3 foot = vec3(${MEMBER.position.x.toFixed(3)}, ${MEMBER.position.y.toFixed(3)}, ${MEMBER.position.z.toFixed(3)});
  float away = length(p.xz - foot.xz);
  if (uMemberSpot.y < 0.001 || away > 3.6) return color;
  vec3 m = (uMemberFrom * vec4(p, 1.0)).xyz;
  color *= mix(1.0, 0.25 + 0.75 * floorNear(m), top * uMemberSpot.y);
  if (uMemberSpot.x < 0.001) return color;
  float cone = smoothstep(0.972, 0.985, dot(normalize(p - foot - uMemberKeyDir * 5.2), -uMemberKeyDir));
  float gleam = pow(max(dot(n, normalize(uMemberRimDir + view)), 1e-4), 40.0) * (1.0 - smoothstep(0.3, 1.6, away)) * 0.02;
  float back = floorCast(m, uMemberRimIn);
  vec3 lit = wood * (uMemberKeyCol * cone * floorCast(m, uMemberKeyIn) * uMemberKeyDir.y * 2.1 + uMemberRimCol * (1.0 - smoothstep(0.2, 1.5, away)) * back * 0.5) + uMemberRimCol * gleam * back;
  return color + lit * top * uMemberSpot.x;
}
`
