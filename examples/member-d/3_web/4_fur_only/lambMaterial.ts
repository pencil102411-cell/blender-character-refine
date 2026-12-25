// 导演羊的三种材质：一根根的毛（面朝镜头的细条带）、露在外面的皮肤和毛底、眼球。
// 每根毛和每个皮肤顶点都带着烘好的 8 个方位的可见度和天光，灯从哪边来就按方位插值（和成员D 同一套 lightRing），所以羊转到哪边影子都对。
// 灯最多五盏，方向和颜色由 lamb.ts 每帧填：影厅舞台上是追光、轮廓光、银幕，摄影棚里是棚灯。
import * as THREE from 'three'
import { litMaterial } from './light'

const vec3s = () => Array.from({ length: 5 }, () => new THREE.Vector3())
const vec4s = () => Array.from({ length: 5 }, () => new THREE.Vector4())

export const lambUniforms = {
  /** 五盏灯：世界里的方向、颜色，以及按羊的朝向换算出的 8 个方位各占几成。底光不分方向 */
  uDir: { value: vec3s() },
  uCol: { value: vec3s() },
  uVa: { value: vec4s() },
  uVb: { value: vec4s() },
  uAmb: { value: new THREE.Vector3() },
  /** 头的转动（四元数）和转轴 */
  uHead: { value: new THREE.Vector4(0, 0, 0, 1) },
  uPivot: { value: new THREE.Vector3() },
  uBreath: { value: 0 },
  /** 上眼皮合下来的角度（弧度） */
  uBlink: { value: 0 },
  uEyePos: { value: [new THREE.Vector3(), new THREE.Vector3()] },
  uEyeAxis: { value: [new THREE.Vector3(), new THREE.Vector3()] },
  /** 左右耳各抬多少（弧度） */
  uEars: { value: new THREE.Vector2() },
  /** 毛的坐标：最小角和一格的长度 */
  uLo: { value: new THREE.Vector3() },
  uStep: { value: 1 },
  /** 一米外一个像素有多宽、毛加粗几倍、远看时收掉多少明暗起伏 */
  uPixel: { value: 0.001 },
  uThick: { value: 1 },
  uDetail: { value: 1 },
  uHover: { value: 0 },
}

const LIGHTS = /* glsl */ `
uniform vec3 uDir[5];
uniform vec3 uCol[5];
uniform vec4 uVa[5];
uniform vec4 uVb[5];
uniform vec3 uAmb;
bool dark(int i) { return uCol[i].x + uCol[i].y + uCol[i].z < 1e-4; }
/** 可见度存的是平方根 */
float ring(vec4 a, vec4 b, int i) { return dot(a, uVa[i]) + dot(b, uVb[i]); }
/** 浅色毛透光，越往深处越暖。毛和毛底用同一条曲线，露出来的底子才不会比毛亮或者暗 */
vec3 through(float t) { return pow(vec3(max(t, 0.02)), vec3(0.78, 0.9, 0.95)); }`

const TURN = /* glsl */ `
vec3 turn(vec3 v, vec4 q) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }`

/** w：头、眼皮（正左负右）、耳朵（正左负右）各跟着动多少 */
const POSE = /* glsl */ `
uniform vec4 uHead;
uniform vec3 uPivot;
uniform float uBreath;
uniform float uBlink;
uniform vec3 uEyePos[2];
uniform vec3 uEyeAxis[2];
uniform vec2 uEars;
uniform vec3 uLo;
uniform float uStep;
${TURN}
float signedByte(float v) { return (v * 255.0 - 128.0) / 127.0; }
void pose(inout vec3 p, inout vec3 n, vec4 w) {
  float lid = signedByte(w.y);
  if (abs(lid) > 0.02 && uBlink > 0.001) {
    int eye = lid > 0.0 ? 0 : 1;
    float a = abs(lid) * uBlink * 0.5;
    vec4 q = vec4(uEyeAxis[eye] * sin(a), cos(a));
    p = uEyePos[eye] + turn(p - uEyePos[eye], q);
    n = turn(n, q);
  }
  float ear = signedByte(w.z);
  if (abs(ear) > 0.02) {
    bool left = ear > 0.0;
    float a = abs(ear) * (left ? -uEars.x : uEars.y) * 0.5;
    vec4 q = vec4(0.0, 0.0, sin(a), cos(a));
    vec3 root = left ? vec3(0.0, 0.84, 0.16) : vec3(0.17, 0.765, 0.13);
    p = root + turn(p - root, q);
    n = turn(n, q);
  }
  float c = (p.y - 0.42) / 0.17;
  p += (n * 0.6 + vec3(0.0, 0.5, 0.0)) * uBreath * exp(-c * c);
  vec4 q = normalize(mix(vec4(0.0, 0.0, 0.0, 1.0), uHead, w.x));
  p = uPivot + turn(p - uPivot, q);
  n = turn(n, q);
}`

/** 毛色存的是平方根（边缘上插值会略小于 0，要先夹住）。直接光照下毛会比 Blender 里反复透射的结果深，指数收小一点补回来 */
const FUR_COLOR = /* glsl */ `
vec3 furColor(vec3 c) { return pow(max(c, vec3(1e-3)), vec3(1.24, 1.2, 1.12)); }`

/** points：一根毛几个点。每根毛是一个实例，a0…是各点的位置。pale：毛尖比毛根偏奶白几成。身上的短毛叠在粉色的皮肤上，要这样才看得出是一层毛；手机没有多重采样，太白会显碎 */
export function hairMaterial(points: number, msaa: boolean, pale: number) {
  const list = Array.from({ length: points }, (_, i) => `a${i}`)
  const material = litMaterial(/* glsl */ `
    color = min(vLit, vec3(1.6)) * (1.0 - 0.2 * min(vUv.x * vUv.x, 1.0));
    ${msaa ? 'alpha = smoothstep(vPick - 0.28, vPick + 0.28, vCover);' : 'if (vCover < vPick) discard;'}
  `, {
    uniforms: lambUniforms,
    header: 'centroid varying vec3 vLit;\ncentroid varying float vCover;\nflat varying float vPick;',
    vertexShader: /* glsl */ `
#define LAST ${points - 1}
#define PALE ${pale.toFixed(2)}
uniform float uPixel;
uniform float uThick;
uniform float uDetail;
uniform float uHover;
${LIGHTS}
${POSE}
${FUR_COLOR}
${list.map((a) => `attribute vec3 ${a};`).join('\n')}
attribute vec4 v0;
attribute vec4 v1;
attribute vec4 col;   // a：毛根的天光
attribute vec4 nr;
attribute vec4 w;     // a：毛尖的天光
varying vec3 vWorld;
varying vec3 vNormal;
varying vec2 vUv;
varying float vAo;
centroid varying vec3 vLit;
centroid varying float vCover;
flat varying float vPick;
/** 明暗主要跟着身体表面走（和毛底同一个算法），毛自己的方向只添一点丝光：根根各亮各的，看着就碎 */
vec3 strand(vec3 T, vec3 N, vec3 V, vec3 L, vec3 tint) {
  float tl = dot(T, L);
  float tv = dot(T, V);
  float sl = sqrt(max(1.0 - tl * tl, 0.0));
  float sv = sqrt(max(1.0 - tv * tv, 0.0));
  float nl = dot(N, L);
  float k = max(sl * sv - tl * tv, 1e-4);
  vec3 lit = tint * 0.36 * clamp(nl * 0.72 + 0.28, 0.0, 1.0) * mix(0.8, 1.06, sl);
  lit += (0.022 * pow(k, 30.0) + tint * 0.10 * pow(k, 8.0)) * clamp(nl + 0.35, 0.0, 1.0);
  lit += sqrt(tint) * pow(clamp(0.5 - 0.5 * dot(V, L), 1e-4, 1.0), 5.0) * sl * 0.34;
  return lit;
}
void main() {
  vec2 sky = vec2(col.a, w.a);
  int i = int(position.y + 0.5);
  float s = position.y / float(LAST);
  vec3 at[LAST + 1] = vec3[LAST + 1](${list.join(', ')});
  vec3 p = uLo + uStep * at[i];
  vec3 along = normalize(at[min(i + 1, LAST)] - at[max(i - 1, 0)] + 1e-4);
  vec3 n = normalize(nr.xyz);
  vec3 q = p + along * 0.001;
  vec3 unused = n;
  pose(q, unused, w);
  pose(p, n, w);
  vec4 world = modelMatrix * vec4(p, 1.0);
  mat3 M = mat3(modelMatrix);
  vec3 T = normalize(M * (q - p));
  vec3 N = normalize(M * n);
  vec3 toCam = cameraPosition - world.xyz;
  float dist = length(toCam);
  vec3 V = toCam / dist;
  // 细过一个像素就画满一个像素，再按该占几成抽掉一些根（vPick）。每根都画成同样的半透明，轮廓上会叠出一圈平的灰边
  float wide = nr.w * (127.0 / 250.0) * 0.001 * uThick * (1.0 - 0.86 * s * s) * length(M[0]);
  float drawn = max(wide, dist * uPixel * 0.5);
  vCover = clamp(wide / drawn * 1.2, 0.0, 1.0);
  vPick = 0.28 + 0.44 * fract(float(gl_InstanceID) * 0.7548776662);
  world.xyz += normalize(cross(T, V) + 1e-6) * position.x * drawn;

  float vary = fract(float(gl_InstanceID) * 0.6180339887) - 0.5;
  // 毛根陷在毛丛里，稍微暗一点就够；压得太深，稀的地方会像扎了一片黑刺
  float deep = mix(mix(1.0, 0.45 + 0.55 * min(sky.x / max(sky.y, 0.05), 1.0), uDetail), 1.0, smoothstep(0.0, 0.8, s));
  vec3 tint = furColor(col.rgb) * mix(1.0, mix(0.9, 1.06, s), uDetail) * (1.0 + vary * 0.2 * uDetail);
  tint = mix(tint, max(tint.r, tint.g) * vec3(1.0, 0.9, 0.8), PALE * smoothstep(0.0, 0.75, s));
  vLit = tint * uAmb * through(mix(sky.x, sky.y, 0.4 + 0.6 * s)) * (0.8 + 0.2 * N.y);
  for (int k = 0; k < 5; k++) if (!dark(k)) vLit += strand(T, N, V, uDir[k], tint) * through(ring(v0, v1, k)) * uCol[k];
  vLit *= deep;
  vLit += tint * vec3(0.5, 0.34, 0.16) * uHover * pow(max(1.0 - abs(dot(N, V)), 1e-4), 2.0);
  vWorld = world.xyz;
  vNormal = N;
  vUv = vec2(position.x, s);
  vAo = sky.y;
  gl_Position = projectionMatrix * viewMatrix * world;
}`,
  })
  material.side = THREE.DoubleSide
  material.alphaToCoverage = msaa
  return material
}

export function skinMaterial() {
  return litMaterial(/* glsl */ `
    vec3 view = normalize(cameraPosition - p);
    // 远看时三角面比像素还小，插值会冲出 0–1，不夹住就是一个刺眼的白方块
    vec4 stored = clamp(vTint, 0.0, 1.0);
    float cover = clamp(vCover, 0.0, 1.0);
    float wool = clamp(vWool, 0.0, 1.0);
    vec3 tint = mix(stored.rgb * stored.rgb, furColor(stored.rgb), cover) * mix(1.0, 0.86, cover);
    // 毛底的细纹；帽子和围巾底下是一团团的绒
    float px = length(fwidth(vLocalPos));
    float curl = vnoise(vLocalPos * 150.0) * (1.0 - smoothstep(0.002, 0.007, px));
    float fine = vnoise(vLocalPos * vec3(900.0, 420.0, 900.0)) * (1.0 - smoothstep(0.0004, 0.0016, px));
    tint *= mix(1.0 + 0.1 * fine * cover, 0.8 + 0.3 * curl + 0.14 * fine, wool);
    vec4 va = clamp(vA, 0.0, 1.0), vb = clamp(vB, 0.0, 1.0);
    // 湿的地方（鼻头、眼皮边）只给一层柔和的、带皮肤颜色的光泽；又亮又白的高光会碎成灰白的片
    float bare = 1.0 - cover;
    vec3 sheen = mix(vec3(0.012), 0.012 + tint * 0.11, stored.a) * bare;
    float tight = mix(14.0, 20.0, stored.a);
    color = tint * uAmb * through(clamp(vSky, 0.0, 1.0));
    for (int i = 0; i < 5; i++) {
      if (dark(i)) continue;
      float seen = clamp(ring(va, vb, i), 0.0, 1.0);
      color += tint * 0.36 * clamp(dot(n, uDir[i]) * 0.72 + 0.28, 0.0, 1.0) * through(seen) * uCol[i];
      color += sheen * pow(max(dot(n, normalize(uDir[i] + view)), 1e-4), tight) * seen * uCol[i];
    }
    color += tint * vec3(0.5, 0.34, 0.16) * uHover * pow(max(1.0 - abs(dot(n, view)), 1e-4), 2.0) * 0.6;
  `, {
    uniforms: lambUniforms,
    header: `${LIGHTS}
uniform float uHover;
centroid varying vec4 vTint;
centroid varying vec4 vA;
centroid varying vec4 vB;
centroid varying float vSky;
centroid varying float vCover;
centroid varying float vWool;
varying vec3 vLocalPos;
${FUR_COLOR}`,
    vertexShader: /* glsl */ `
${POSE}
attribute vec4 nr;
attribute vec4 col;
attribute vec4 v0;
attribute vec4 v1;
attribute float sky;
attribute vec4 w;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec2 vUv;
varying float vAo;
centroid varying vec4 vTint;
centroid varying vec4 vA;
centroid varying vec4 vB;
centroid varying float vSky;
centroid varying float vCover;
centroid varying float vWool;
varying vec3 vLocalPos;
void main() {
  vec3 p = uLo + uStep * position;
  vec3 n = normalize(nr.xyz);
  vLocalPos = p;
  pose(p, n, w);
  vec4 world = modelMatrix * vec4(p, 1.0);
  vWorld = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * n);
  vUv = vec2(0.0);
  vAo = sky;
  vTint = col;
  vA = v0;
  vB = v1;
  vSky = sky;
  vCover = nr.w;
  vWool = w.w;
  gl_Position = projectionMatrix * viewMatrix * world;
}`,
  })
}

export function eyeMaterial(map: THREE.Texture, center: THREE.Vector3, up: THREE.Vector3) {
  return litMaterial(/* glsl */ `
    vec3 view = normalize(cameraPosition - p);
    vec3 iris = max(texture2D(uMap, vUv).rgb, vec3(1e-3));
    iris = pow(iris, vec3(2.2)) * vec3(0.34, 0.3, 0.3);
    // 上眼皮压下来的影子
    float lid = mix(0.35, 1.0, 1.0 - smoothstep(0.02, 0.34, vLift));
    vec3 r = reflect(-view, n);
    vec3 lit = uAmb + uHover * vec3(0.12, 0.09, 0.05);
    for (int i = 0; i < 5; i++) lit += (0.16 + 0.3 * max(dot(n, uDir[i]), 0.0)) * uCol[i] * (i == 0 || i == 1 ? 1.0 : 0.35);
    color = iris * lid * lit;
    // 眼神光：主光的一个亮点，加上棚里一块大柔光的影子
    float glint = pow(max(dot(r, uDir[0]), 1e-4), 260.0) * 1.7 + smoothstep(0.9, 0.96, dot(r, normalize(uDir[0] + vec3(0.3, -0.2, 0.35)))) * 0.035;
    color += glint * lid * uCol[0] + pow(max(dot(r, uDir[3]), 1e-4), 40.0) * uCol[3] * 0.3;
  `, {
    uniforms: { ...lambUniforms, uMap: { value: map }, uCenter: { value: center }, uUp: { value: up } },
    header: `${LIGHTS}\nuniform float uHover;\nuniform sampler2D uMap;\nvarying float vLift;`,
    vertexShader: /* glsl */ `
uniform vec4 uHead;
uniform vec3 uPivot;
uniform vec3 uLo;
uniform float uStep;
uniform vec3 uCenter;
uniform vec3 uUp;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec2 vUv;
varying float vAo;
varying float vLift;
${TURN}
void main() {
  vec3 p = uLo + uStep * position;
  vec3 n = normalize(p - uCenter);
  vLift = dot(n, uUp);
  vec4 world = modelMatrix * vec4(uPivot + turn(p - uPivot, uHead), 1.0);
  vWorld = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * turn(n, uHead));
  vUv = uv;
  vAo = 1.0;
  gl_Position = projectionMatrix * viewMatrix * world;
}`,
  })
}
