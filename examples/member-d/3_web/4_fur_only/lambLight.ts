// 导演羊的站位和给它打的两盏灯。羊身上（lambMaterial.ts）和它脚下的舞台木板（model.ts）共用这一份。
import * as THREE from 'three'

/** 站位。灯的方向和朝向改了要重跑 blender/lamb/build_lamb.py：毛里的遮光和地上的影子是按它们烘的 */
export const LAMB = { position: new THREE.Vector3(-5.15, 0.552, 1.8), turn: -0.12, scale: 1.25 }
/** 地板影子图覆盖的边长（羊自己的尺寸，米） */
const SHADE = 3.6

const white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1)
white.needsUpdate = true

export const lambLight = {
  /** 主光：左前上方的暖白追光 */
  uKeyDir: { value: new THREE.Vector3(-1.75, 3.3, 3.1).normalize() },
  uKeyCol: { value: new THREE.Color(1.0, 0.9, 0.8).multiplyScalar(2.35) },
  /** 轮廓光：右后上方，勾毛边 */
  uRimDir: { value: new THREE.Vector3(1.9, 2.5, -2.0).normalize() },
  uRimCol: { value: new THREE.Color(1.0, 0.84, 0.7).multiplyScalar(2.0) },
  /** 两盏灯的总开关：0 灭，1 亮 */
  uSpot: { value: 0 },
  uLambPos: { value: LAMB.position },
  /** 世界坐标换到影子图：cos、sin、边长 */
  uLambTurn: { value: new THREE.Vector3(Math.cos(LAMB.turn), Math.sin(LAMB.turn), SHADE * LAMB.scale) },
  /** 影子图：主光、轮廓光、银幕光、天光各剩多少 */
  uLambShade: { value: white as THREE.Texture },
}

export const SPOT_HEADER = /* glsl */ `
uniform vec3 uKeyDir;
uniform vec3 uKeyCol;
uniform vec3 uRimDir;
uniform vec3 uRimCol;
uniform float uSpot;`

/** 舞台木板用：stageSpot 把光斑、影子和脚下的接触阴影加到已经算好的木板颜色上 */
export const STAGE_SPOT = /* glsl */ `${SPOT_HEADER}
uniform vec3 uLambPos;
uniform vec3 uLambTurn;
uniform sampler2D uLambShade;
vec3 stageSpot(vec3 color, vec3 wood, vec3 p, vec3 n, vec3 view, float top) {
  vec2 d = p.xz - uLambPos.xz;
  vec2 st = vec2(d.x * uLambTurn.x - d.y * uLambTurn.y, d.x * uLambTurn.y + d.y * uLambTurn.x) / uLambTurn.z + 0.5;
  vec4 shade = all(lessThan(abs(st - 0.5), vec2(0.499))) ? texture2D(uLambShade, st) : vec4(1.0);
  color *= mix(1.0, 0.25 + 0.75 * shade.a, top);
  if (uSpot < 0.001) return color;
  float away = length(d);
  float cone = smoothstep(0.972, 0.985, dot(normalize(p - uLambPos - uKeyDir * 5.2), -uKeyDir));
  float gleam = pow(max(dot(n, normalize(uRimDir + view)), 1e-4), 40.0) * (1.0 - smoothstep(0.3, 1.6, away)) * 0.02;
  vec3 lit = wood * (uKeyCol * cone * shade.r * uKeyDir.y * 2.1 + uRimCol * (1.0 - smoothstep(0.2, 1.5, away)) * shade.g * 0.5) + uRimCol * gleam * shade.g;
  return color + lit * top * uSpot;
}
`
