// 人物特写：左右拖转人、上下拖转镜头、滚轮或双指从全身拉到脸。灯固定、人转动，所以遮光按 8 个方位烘好再插值。
// 模型由 web_export.py、web_pack.py 生成。这份是能直接跑的起点：眼睛、表情、换灯、点选这些每个角色不一样，做法见 references/09。
import * as THREE from 'three'
import { HairSim } from './hair-sim.js'
import { crc32, open, readGuide, readMesh, readStrands } from './unpack.js'

const RAD = Math.PI / 180
const query = new URLSearchParams(location.search)
const PHONE = matchMedia('(pointer: coarse)').matches
/** 查问题用：网址加 ?show=color|light|normal|side，只看底色、天光、法线、正反面（红色是露出来的背面，多半是裂缝） */
const SHOW = { color: 'a', light: 'vec3(vSky)', normal: 'n * 0.5 + 0.5', side: 'gl_FrontFacing ? vec3(0.8) : vec3(1.0, 0.0, 0.0)' }[query.get('show')]
const STILL = matchMedia('(prefers-reduced-motion: reduce)').matches

/** 五盏灯：方位、仰角（度，0 是正前）、强度、颜色。主光、侧面补光、身后两盏轮廓光（一暖一冷）、低处补光。照 Blender 里的灯填 */
const LIGHTS = [
  [32, 28, 9, [1, 0.97, 0.95]],
  [-50, 10, 2.2, [0.9, 0.93, 1]],
  [150, 35, 11, [1, 0.78, 0.66]],
  [-150, 35, 8, [0.75, 0.8, 1]],
  [4, -14, 2.6, [1, 0.97, 0.95]],
]
/** 毛发明暗：环境光、漫反射、表面高光、逆光透光各几成。换了发色要对着 Blender 参考图重新拟合 */
const LOOK = {
  hair: { gain: [1.524, 0.272, 0.699, 20.973], pow: [4, 0.325, 1.31, 0.737], edge: [1, 0.3, 0.606, 0.381], lobe: [0.085, 7.698, 0.184, 0.052], lights: [1, 0.2, 2.081, 1.368, 0.2] },
  fur: { gain: [0.146, 0.188, 0.189, 1.521], pow: [0.695, 0.686, 0.333, 0.675], edge: [1, 0.3, 1.567, 0.001], lobe: [0.3, 2.177, 0.19, 0.581], lights: [1, 1.7, 0.86, 0.951, 0.271] },
}

const COMMON = /* glsl */ `
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
uniform vec3 uDir[5]; uniform vec3 uCol[5]; uniform vec4 uVa[5]; uniform vec4 uVb[5];   // 灯的方向换算到人的坐标里，每帧在 CPU 上算
uniform vec3 uAmb; uniform float uExp; uniform vec3 uCam; uniform float uPx; uniform float uTall;
float ring(vec4 a, vec4 b, int i) { return dot(a, uVa[i]) + dot(b, uVb[i]); }
vec3 enc(vec3 c) {   // 暗部不动，最亮处慢慢收住；再转成屏幕颜色
  c = max(c * uExp, 0.0);
  c = mix(c, 1.0 - 0.3 * exp(-(c - 0.7) / 0.3), step(0.7, c));
  return mix(c * 12.92, 1.055 * pow(max(c, 1e-5), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}`

const MESH_VERTEX = COMMON + /* glsl */ `
attribute vec4 v0; attribute vec4 v1; attribute float sky;
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vA; varying vec4 vB; varying float vSky;
void main() {
  vN = normal; vP = position; vUv = uv; vA = v0; vB = v1; vSky = sky;
  vec3 p = position;
#ifdef CLEAR
  p += normalize(uCam - p) * 0.0003 * uTall;   // 叠在皮肤上的渐隐片往镜头推一点点。别用 polygonOffset：侧对镜头的面会被推过头
#endif
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`
const MESH_FRAGMENT = COMMON + /* glsl */ `
uniform sampler2D uMap; uniform sampler2D uRm; uniform sampler2D uNrm; uniform mat3 uTurn; uniform vec3 uColor; uniform vec3 uSurface;
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vA; varying vec4 vB; varying float vSky;
void main() {
  vec3 a = uColor, n = normalize(vN), v = normalize(uCam - vP);
  float ro = uSurface.x, me = uSurface.y, alpha = uSurface.z, bump = 0.0;
  vec3 gx = dFdx(vN), gy = dFdy(vN);   // 求导要放在分支外面，写进分支里结果没有定义
#ifdef MAPS
  vec4 t = texture2D(uMap, vUv); vec2 q = texture2D(uRm, vUv).rg; vec3 o = texture2D(uNrm, vUv).rgb;
  a = t.rgb; alpha *= t.a; ro = q.r; me = q.g;
  if (dot(o, o) > 0.08) {   // 全黑的是没烘到，用网格自己的法线
    o = normalize(uTurn * (o * 2.0 - 1.0));
    if (dot(o, n) > 0.1) n = o;
  }
#endif
  if (alpha < 0.01) discard;
  bool back = dot(n, v) < 0.0 && !gl_FrontFacing;
  if (back) n = -n;
  // 皮肤：红光往暗处渗一点，脸才不像塑料
  float skin = smoothstep(0.10, 0.22, a.r - a.b) * smoothstep(0.22, 0.36, a.r) * (1.0 - me);
  vec3 w = vec3(0.22, 0.09, 0.06) * skin;
  float nv = max(dot(n, v), 0.0), k = max(ro * ro, 0.02), f0 = mix(0.04, 0.028, skin);
  k = sqrt(min(k * k + min(0.5 * (dot(gx, gx) + dot(gy, gy)), 0.2), 1.0));   // 曲面太弯的地方放宽高光，远看不闪点
  vec3 F0 = mix(vec3(f0), a, me), dif = a * (1.0 - me), c = dif * uAmb / 3.14159 * mix(vSky, 1.0, 0.18);
  c += uAmb / 3.14159 * (0.6 + 0.4 * reflect(-v, n).y) * vSky * F0 * (1.0 - 0.6 * ro * (1.0 - me));
  for (int i = 0; i < 5; i++) {
    vec3 l = uDir[i], hv = normalize(l + v);
    float s = clamp(ring(vA, vB, i), 0.0, 1.0), nl = dot(n, l), nh = max(dot(n, hv), 0.0), vh = max(dot(v, hv), 0.0);
    vec3 d = clamp((nl + w) / (1.0 + w), 0.0, 1.0);
    nl = max(nl, 0.0);
    float e = nh * nh * (k * k - 1.0) + 1.0, D = k * k / (3.14159 * e * e);
    float g = nl + sqrt(k * k + (1.0 - k * k) * nl * nl), h = nv + sqrt(k * k + (1.0 - k * k) * nv * nv), m = max(1.0 - vh, 0.0);
    c += uCol[i] * s * (dif * d / 3.14159 + nl * D / max(g * h, 1e-4) * (F0 + (1.0 - F0) * m * m * m * m * m));
  }
  gl_FragColor = vec4(${SHOW ?? 'enc(c)'}, alpha);
}`

// 一根毛是一条朝着镜头的面片，点从整数贴图里取，光在顶点里算。K 每根几个点，MOVES 跟引导发走，BANG 是刘海（半透明）
const STRAND_VERTEX = COMMON + /* glsl */ `
attribute vec4 colour; attribute vec4 bind;
uniform usampler2D uPts; uniform sampler2D uGuide; uniform vec3 uLo; uniform float uStep; uniform float uThick; uniform float uAxisZ; uniform float uLift; uniform float uNeck;
uniform vec4 uGain; uniform vec4 uPow; uniform vec4 uEdge; uniform vec4 uLobe; uniform float uLit[5]; uniform float uSwing;
varying vec3 vLit; varying float vCov; varying float vX; flat varying float vId; varying float vEdge;
uvec4 raw(int i, int j) { return texelFetch(uPts, ivec2((i % PER) * K + j, i / PER), 0); }
vec3 at(int i, int j) {
  uvec4 t = raw(i, j);
  vec3 r = uLo + uStep * vec3(float(t.x & 65535u), float(t.x >> 16), float(t.y & 65535u));
#ifdef MOVES
  int b = int((bind.x + 0.5) / 1000.0), a = int(bind.x + 0.5) - 1000 * b, c = int(bind.y + 0.5);
  r += bind.z * texelFetch(uGuide, ivec2(j, a), 0).xyz + bind.w * texelFetch(uGuide, ivec2(j, b), 0).xyz + (1.0 - bind.z - bind.w) * texelFetch(uGuide, ivec2(j, c), 0).xyz;
#else
  float s = float(j) / float(K - 1);
  r += uSwing * s * s * vec3(r.z - uAxisZ, 0.0, -r.x);   // 皮草整体轻摆：毛尖绕身体落后一点，毛根不动
#endif
  return r;
}
void main() {
  int i = gl_InstanceID, j = int(position.y + 0.5);
  uvec4 t = raw(i, j);
  vec4 a = vec4(t.z & 255u, (t.z >> 8) & 255u, (t.z >> 16) & 255u, t.z >> 24) / 255.0, b = vec4(t.w & 255u, (t.w >> 8) & 255u, (t.w >> 16) & 255u, t.w >> 24) / 255.0;
  float sky = float((t.y >> 16) & 255u) / 255.0, s = position.y / float(K - 1), rnd = fract(float(i) * 0.61803);
  a *= a; b *= b; sky *= sky;
  vec3 p = at(i, j), T = normalize(at(i, min(j + 1, K - 1)) - at(i, max(j - 1, 0)) + 1e-7);
#ifdef FUR
  float taper = 1.0 - 0.92 * s * s, root = s < 0.55 ? mix(0.22, 1.0, s / 0.55) : mix(1.0, 1.45, (s - 0.55) / 0.45), shine = 1.0;
  vec3 O = normalize(vec3(p.x, 0.0, p.z - uAxisZ) + 1e-5);
  a = max(a, 0.09); b = max(b, 0.09); sky = max(sky, 0.25);
#else
  float taper = 1.0 - 0.55 * s * s * s - 0.40 * smoothstep(0.86, 1.0, s), root = mix(0.10, 1.0, min(s / 0.3, 1.0)), shine = mix(0.09, 1.0, clamp((s / 0.3 - 0.3) / 0.7, 0.0, 1.0));
  vec3 O = normalize(vec3(p.x, max(p.y - uNeck - 0.115 * uTall, 0.0), p.z - uAxisZ) + 1e-5);   // 整头发当成一个有体积的面，明暗跟着头形走
#endif
  vec3 v = uCam - p;
  float dist = length(v);
  v /= dist;
  float wide = colour.w * uThick * taper, drawn = max(wide, dist * uPx * 0.5);   // 至少画半个像素宽，不够的部分记成覆盖率
  vCov = clamp(wide / drawn * 1.1, 0.0, 1.0);
#ifdef BANG
  vCov *= 0.84 * (1.0 - 0.8 * smoothstep(0.70, 1.0, s));   // 刘海薄一点、发梢化开，透出额头和眉毛
#endif
  vEdge = uEdge.y * smoothstep(1.2, 5.0, 2.0 * drawn / (dist * uPx));
  p += normalize(cross(T, v) + 1e-6) * position.x * drawn;
  vec3 tint = pow(max(colour.rgb, 1e-5), vec3(uPow.w)) * (0.85 + 0.3 * rnd) * root;
  float tv = dot(T, v), sv = max(1.0 - abs(dot(O, v)), 0.0), rim = sv * sv * sv * uEdge.w;
  vec3 c = tint * uAmb / 3.14159 * pow(max(sky, 1e-4), uPow.y) * uGain.x;
  for (int k = 0; k < 5; k++) {
    vec3 l = uDir[k];
    float vis = clamp(ring(a, b, k), 1e-4, 1.0), tl = dot(T, l), sl = sqrt(max(1.0 - tl * tl, 0.0));
    float th = asin(clamp(tl, -1.0, 1.0)) + asin(clamp(tv, -1.0, 1.0)), cphi = clamp(dot(normalize(l - tl * T + 1e-5), normalize(v - tv * T + 1e-5)), -1.0, 1.0);
    float ts = th - uLobe.x + (rnd - 0.5) * 0.08;
    float R = exp(-ts * ts / (uLobe.z * uEdge.z)) * sqrt(max(0.5 + 0.5 * cphi, 0.0)), TT = exp(-th * th / uLobe.w) * pow(max(0.5 - 0.5 * cphi, 1e-5), uLobe.y);
    vec3 dif = tint * sl * (0.72 + 0.28 * cphi) * (0.34 * pow(max(0.5 + 0.5 * dot(O, l), 1e-5), uPow.x) + rim * vis);
    c += uCol[k] * uLit[k] * (dif * uGain.y + vec3(0.055) * shine * R * sl * pow(vis, uPow.z) * uGain.z + pow(max(tint, 1e-5), vec3(0.6)) * TT * 0.35 * vis * uGain.w);
  }
  float hl = max(c.r, max(c.g, c.b)) / 1.15;
  c /= sqrt(sqrt(1.0 + hl * hl * hl * hl));   // 最亮处收住，逆光的发梢不会变成白点
  vLit = c; vX = position.x; vId = rnd;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
#if defined(MOVES) && !defined(BANG)
  // 甩起来时搭在肩上的头发会蹭进衣服：只在深度上朝镜头提一点，屏幕上的位置不变。身体另一侧的不提，免得透过肩膀露出来
  float side = dot(normalize(vec3(p.x, 0.0, p.z - uAxisZ) + 1e-5), v), lift = uLift * smoothstep(0.02, -0.02, (p.y - uNeck) / uTall) * smoothstep(-0.55, -0.15, side);
  vec4 near = projectionMatrix * modelViewMatrix * vec4(p + v * lift, 1.0);
  gl_Position.z = near.z / near.w * gl_Position.w;
#endif
}`
const STRAND_FRAGMENT = COMMON + /* glsl */ `
varying vec3 vLit; varying float vCov; varying float vX; flat varying float vId; varying float vEdge;
void main() {
  float a = vCov;
#ifndef BANG
  // 写深度，不能半透明。不足一个像素的按概率整根画或不画：多根叠在一起会真的变密。用 alphaToCoverage 的话总盖住同一批采样点，叠多少层都不加厚
  if (vCov * 1.15 < fract(vId * 91.73 + 0.37)) discard;
  a = 1.0;
#endif
  gl_FragColor = vec4(enc(max(vLit, 0.0) * (1.0 - vEdge * min(vX * vX, 1.0))), a);
}`

const FLOOR_VERTEX = /* glsl */ `
uniform mat4 uToModel; varying vec3 vM; varying vec2 vW;
void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xz; vM = (uToModel * w).xyz; gl_Position = projectionMatrix * viewMatrix * w; }`
const FLOOR_FRAGMENT = COMMON + /* glsl */ `
uniform sampler2D uFloor; uniform vec2 uAxis; uniform vec4 uShadow; uniform vec2 uShadow2;   // 影子图：长、往回多少、宽、接触阴影多宽；烘的时候灯的仰角
varying vec3 vM; varying vec2 vW;
float tile(int k, vec2 q) {
  vec2 st = vec2((q.x + uShadow.y) / uShadow.x, q.y / uShadow.z + 0.5), e = min(st, 1.0 - st);
  if (min(e.x, e.y) <= 0.0) return 1.0;
  float s = texture2D(uFloor, vec2(clamp(st.x * 160.0, 0.5, 159.5) / 288.0, (float(k) * 64.0 + clamp(st.y * 64.0, 0.5, 63.5)) / 512.0)).r;
  return mix(1.0, s, smoothstep(0.0, 0.08, min(e.x, e.y)));
}
float throwShadow(vec2 m, vec3 l) {   // 8 个方位各一张，存在“顺着光往外”的坐标里，灯转到两个方位之间也不会重影
  float f = length(l.xz), t = atan(l.x, l.z) / 0.785398;
  if (t < 0.0) t += 8.0;
  int k = int(floor(t)) & 7;
  vec2 h = l.xz / f, q = vec2(-dot(m, h) * (l.y / f) / uShadow2.x, m.x * h.y - m.y * h.x);
  return mix(tile(k, q), tile((k + 1) & 7, q), fract(t));
}
void main() {
  vec2 m = vM.xz - uAxis, g = m / uShadow.w + 0.5, e = min(g, 1.0 - g);
  float r = length(vW) / uTall, ao = mix(1.0, texture2D(uFloor, vec2(160.0 + clamp(g.x * 128.0, 0.5, 127.5), clamp(g.y * 128.0, 0.5, 127.5)) / vec2(288.0, 512.0)).r, smoothstep(0.0, 0.1, min(e.x, e.y)));
  vec3 light = uAmb / 3.14159 * ao;
  for (int i = 0; i < 5; i++) if (uDir[i].y > 0.02) light += uCol[i] * uDir[i].y / 3.14159 * throwShadow(m, uDir[i]);
  gl_FragColor = vec4(enc(vec3(0.108, 0.086, 0.069) * light * ao * mix(0.03, 1.0, exp(-r * r * 1.9))), 1.0 - smoothstep(0.75, 1.9, r));
}`
const BACK_VERTEX = 'varying vec2 vS; void main() { vS = position.xy; gl_Position = vec4(position.xy, 1.0, 1.0); }'
const BACK_FRAGMENT = COMMON + /* glsl */ `
uniform float uAspect; varying vec2 vS;
void main() { vec2 d = vec2(vS.x * uAspect, vS.y - 0.12) / vec2(1.15, 1.0); gl_FragColor = vec4(enc(mix(vec3(0.0052, 0.0046, 0.0044), vec3(0.030, 0.0255, 0.0225), exp(-dot(d, d) * 1.1))), 1.0); }`

const canvas = document.querySelector('canvas'), note = document.querySelector('p')
const say = (text) => { note.textContent = text; note.hidden = !text }
const renderer = new THREE.WebGLRenderer({ canvas, antialias: !PHONE, powerPreference: 'high-performance' })
renderer.outputColorSpace = THREE.LinearSRGBColorSpace   // 着色器自己转屏幕颜色
renderer.setPixelRatio(Math.min(devicePixelRatio, PHONE ? 2 : 1.5))
const scene = new THREE.Scene(), stand = new THREE.Group(), body = new THREE.Group(), camera = new THREE.PerspectiveCamera()
scene.add(stand.add(body))

const list = (n, make) => Array.from({ length: n }, make)
const dirs = LIGHTS.map(([az, el]) => new THREE.Vector3(Math.sin(az * RAD) * Math.cos(el * RAD), Math.sin(el * RAD), Math.cos(az * RAD) * Math.cos(el * RAD)))
const shared = {
  uDir: { value: list(5, () => new THREE.Vector3()) }, uVa: { value: list(5, () => new THREE.Vector4()) }, uVb: { value: list(5, () => new THREE.Vector4()) },
  uCol: { value: LIGHTS.map(([, , power, c]) => new THREE.Vector3(...c).multiplyScalar(power / (Math.PI * 1.69))) },
  uAmb: { value: new THREE.Vector3(0.42, 0.42, 0.44).multiplyScalar(0.62 * Math.PI) }, uExp: { value: 2 ** 0.45 },
  uCam: { value: new THREE.Vector3() }, uPx: { value: 0 }, uTall: { value: 1 }, uGuide: { value: null }, uSwing: { value: 0 }, uLift: { value: 0 }, uAxisZ: { value: 0 }, uNeck: { value: 0 },
}
const material = (vertexShader, fragmentShader, uniforms, options = {}) => new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms: { ...shared, ...uniforms }, side: THREE.DoubleSide, ...options })
const BLENDED = { transparent: true, blending: THREE.NormalBlending }

let NAME, meta, base, sim, guide, strands = [], quality = 1, level = 'none'
let turn = STILL ? 0 : -46 * RAD, speed = 0, tilt = 0, goalTilt = 0, zoom = 0, goalZoom = 0, goalTurn = 0, mode = 'spring', dragged = 0, swing = 0, swingSpeed = 0, lastSpeed = 0

/** 灯在人的坐标里朝哪 → 8 个方位的插值权重 */
function lightRing({ x, z }, a, b) {
  const t = (Math.atan2(x, z) / (Math.PI / 4) + 8) % 8, i = Math.floor(t) & 7, w = new Array(8).fill(0)
  w[i] = 1 - (t - Math.floor(t))
  w[(i + 1) & 7] += t - Math.floor(t)
  a.set(w[0], w[1], w[2], w[3])
  b.set(w[4], w[5], w[6], w[7])
}

const file = (name) => new URL(name, new URL(query.get('from') || './', location.href)).href
async function texture(name, color) {
  const map = await new THREE.TextureLoader().loadAsync(file(name))
  map.flipY = true
  map.anisotropy = 8
  if (color) map.colorSpace = THREE.SRGBColorSpace
  return map
}

const sharper = []
async function addMesh(m) {
  const d = readMesh(m, base.bytes), geometry = new THREE.BufferGeometry()
  for (const [key, width] of [['position', 3], ['normal', 3], ['uv', 2], ['v0', 4], ['v1', 4], ['sky', 1]]) geometry.setAttribute(key, new THREE.BufferAttribute(d[key], width))
  geometry.setIndex(new THREE.BufferAttribute(d.index, 1))
  const uniforms = { uColor: { value: new THREE.Vector3(...m.color) }, uSurface: { value: new THREE.Vector3(m.roughness, m.metallic, m.alpha) }, uTurn: { value: new THREE.Matrix3().fromArray(m.turn).transpose() } }
  const defines = {}
  if (m.maps.color) {
    defines.MAPS = 1
    // 大贴图有两份：[小的, 大的]。先用小的，特写时 sharpen 再换
    await Promise.all([['uMap', 'color'], ['uRm', 'rm'], ['uNrm', 'nrm']].map(async ([slot, kind]) => {
      const names = m.maps[kind], uniform = uniforms[slot] = { value: await texture(names[0], kind === 'color') }
      if (names[1]) sharper.push(async () => {
        const big = await texture(names[1], kind === 'color')
        renderer.initTexture(big)
        uniform.value.dispose()
        uniform.value = big
      })
    }))
  }
  const glass = m.alpha < 0.99
  if (m.clear) defines.CLEAR = 1
  const mesh = new THREE.Mesh(geometry, material(MESH_VERTEX, MESH_FRAGMENT, uniforms, { defines, ...(glass || m.clear ? { ...BLENDED, depthWrite: !glass } : {}) }))
  mesh.name = m.name
  mesh.renderOrder = glass ? 4 : m.clear ? 1 : 0      // 皮肤 → 渐隐片 → 头发 → 刘海 → 镜片
  body.add(mesh)
}

/** full 没到时先画 base 里那几档 */
function buildStrands(full) {
  const old = strands
  strands = meta.strands.map((m, index) => {
    const parts = [{ slots: m.base, bytes: base.bytes }]
    if (full?.meta.strands[index]) parts.push({ slots: full.meta.strands[index], bytes: full.bytes })
    const d = readStrands(m, parts), { K } = m
    const points = new THREE.DataTexture(d.points, d.perRow * K, d.rows, THREE.RGBAIntegerFormat, THREE.UnsignedIntType)
    points.internalFormat = 'RGBA32UI'
    points.needsUpdate = true
    const geometry = new THREE.InstancedBufferGeometry(), ribbon = [], order = []
    for (let j = 0; j < K; j++) {
      ribbon.push(-1, j, 0, 1, j, 0)
      if (j) order.push(2 * j - 2, 2 * j - 1, 2 * j, 2 * j - 1, 2 * j + 1, 2 * j)
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ribbon), 3))
    geometry.setAttribute('colour', new THREE.InstancedBufferAttribute(d.colour, 4))
    if (m.base.bind) geometry.setAttribute('bind', new THREE.InstancedBufferAttribute(d.bind, 4))
    geometry.setIndex(order)
    const v4 = (a) => ({ value: new THREE.Vector4(...a) }), look = LOOK[m.kind], thick = { value: 1 }
    const defines = { K, PER: d.perRow, ...(m.base.bind ? { MOVES: 1 } : {}), ...(m.kind === 'fur' ? { FUR: 1 } : {}), ...(m.blend ? { BANG: 1 } : {}) }
    const mesh = new THREE.Mesh(geometry, material(STRAND_VERTEX, STRAND_FRAGMENT, {
      uPts: { value: points }, uLo: { value: new THREE.Vector3(...m.lo) }, uStep: { value: m.step }, uThick: thick,
      uGain: v4(look.gain), uPow: v4(look.pow), uEdge: v4(look.edge), uLobe: v4(look.lobe), uLit: { value: look.lights },
    }, { defines, ...(m.blend ? { ...BLENDED, depthWrite: false } : {}) }))
    mesh.frustumCulled = false
    mesh.renderOrder = m.blend ? 3 : 2      // 刘海单独一遍：半透明叠加、不写深度，排在长发后面
    mesh.name = m.name
    body.add(mesh)
    return { ...m, have: d.n, mesh, geometry, thick, points }
  })
  for (const s of old) {
    body.remove(s.mesh)
    s.geometry.dispose()
    s.mesh.material.dispose()
    s.points.dispose()
  }
}

/** 发丝不到一个像素宽时，少画几根、每根加粗 */
function pickTiers(distance) {
  const unit = shared.uPx.value * distance / shared.uTall.value
  for (const s of strands) {
    const need = s.kind === 'fur' ? Math.max(0.1, 0.0011 / unit) : Math.max(0.08, 0.00038 / unit)
    const want = s.blend ? s.count : Math.min(1, need) * quality * (PHONE ? 0.5 : 1) * s.count * 0.92
    const n = Math.min(s.tiers.find((t) => t >= want) ?? s.count, s.have)
    s.geometry.instanceCount = n
    s.thick.value = (n / s.count) ** -0.9
  }
}

// ---------- 镜头。机位固定，拉近靠收窄视角，脸不会因为透视变形
const aspect = () => innerWidth / innerHeight
const extent = (z = zoom) => {
  const full = 1.24 * Math.max(meta.tall, meta.wide * 0.95 / aspect()), face = 0.175 * Math.max(meta.tall, meta.tall * 0.9 / aspect())
  return full * (face / full) ** z
}
function frame() {
  const ext = extent(), distance = 3.5 / meta.metres, near = THREE.MathUtils.smoothstep(zoom, 0, 0.8), { clamp, lerp } = THREE.MathUtils
  const y = clamp(meta.top + 0.03 * meta.tall - 0.46 * ext, (meta.top + meta.floor) / 2, meta.face[1])
  const angle = Math.max(tilt, Math.asin(clamp((meta.floor + 0.05 * meta.tall - y) / distance, -1, 1)))      // 不钻到地板下面
  camera.position.set(0, y + Math.sin(angle) * distance, Math.cos(angle) * distance)
  camera.lookAt(0, y, 0)
  camera.fov = 2 * Math.atan(ext / 2 / distance) / RAD
  camera.aspect = aspect()
  camera.near = distance * 0.3
  camera.far = distance * 6
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
  stand.rotation.y = turn
  // 全身时绕身体中间转，拉近后绕头转，脸不会转出画面
  body.position.set(-lerp(meta.axis[0], meta.face[0], near), 0, -lerp(meta.axis[1], (meta.face[2] + meta.neck[2]) / 2, near))
  stand.updateMatrixWorld(true)
  shared.uPx.value = ext / distance / renderer.domElement.height
  body.worldToLocal(shared.uCam.value.copy(camera.position))
  dirs.forEach((d, i) => lightRing(shared.uDir.value[i].copy(d).applyAxisAngle(THREE.Object3D.DEFAULT_UP, -turn), shared.uVa.value[i], shared.uVb.value[i]))
  floorUniforms.uToModel.value.copy(body.matrixWorld).invert()
  backUniforms.uAspect.value = aspect()
  pickTiers(shared.uCam.value.distanceTo(new THREE.Vector3(...meta.face)))
}

function update(dt) {
  const before = turn, ease = (rate) => 1 - Math.exp(-dt * rate)
  turn += dragged
  dragged = 0
  if (mode === 'coast') {
    turn += speed * (1 - Math.exp(-dt * 2.4)) / 2.4
    speed *= Math.exp(-dt * 2.4)
    if (Math.abs(speed) < 0.01) { speed = 0; mode = 'idle' }
  } else if (mode === 'spring') {
    const steps = Math.max(1, Math.ceil(dt * 120)), h = dt / steps
    for (let i = 0; i < steps; i++) {
      speed += (-12.96 * (turn - goalTurn) - 7.2 * speed) * h
      turn += speed * h
    }
    if (Math.abs(turn - goalTurn) < 1e-3 && Math.abs(speed) < 0.01) { speed = 0; mode = 'idle' }
  }
  tilt += (goalTilt - tilt) * ease(12)
  zoom += (goalZoom - zoom) * ease(6.5)
  const turned = turn - before
  if (sim?.step(dt, turned * (STILL ? 0.25 : 1))) guide.needsUpdate = true
  if (sim) shared.uLift.value = 0.045 * meta.tall * Math.min(1, sim.reach / (0.02 * meta.tall))
  // 皮草像单摆一样轻摆，由转动的加速度带起来
  const now = turned / Math.max(dt, 1e-3), push = THREE.MathUtils.clamp((now - lastSpeed) / Math.max(dt, 1e-3), -90, 90) * (STILL ? 0 : 0.75), W = 2.1 * 2 * Math.PI
  lastSpeed = now
  for (let i = 0, n = Math.max(1, Math.ceil(dt * 120)), h = dt / n; i < n; i++) {
    swingSpeed = (swingSpeed + (push - W * W * swing) * h) / (1 + 0.64 * W * h)
    swing += swingSpeed * h
  }
  shared.uSwing.value = 0.09 * Math.tanh(swing / 0.09)
  frame()
}

// ---------- 操作
const fingers = new Map()
let pinch = 0, last = 0, velocity = 0
const radians = () => THREE.MathUtils.clamp(extent() / innerHeight / (THREE.MathUtils.lerp(0.2, 0.09, zoom) * meta.tall), 0.002, 0.0065)
canvas.addEventListener('pointerdown', (e) => {
  if (e.button) return      // 右键、中键不管
  canvas.setPointerCapture(e.pointerId)
  fingers.set(e.pointerId, [e.clientX, e.clientY])
  mode = 'drag'; speed = velocity = 0; last = e.timeStamp; goalTilt = tilt
})
canvas.addEventListener('pointermove', (e) => {
  const from = fingers.get(e.pointerId)
  if (!from || !meta) return
  const dx = e.clientX - from[0], dy = e.clientY - from[1]
  fingers.set(e.pointerId, [e.clientX, e.clientY])
  if (fingers.size > 1) {
    const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1])
    if (pinch) zoomBy(pinch / d)
    pinch = d
    return
  }
  const k = radians(), ms = Math.max(1, e.timeStamp - last)
  dragged += dx * k
  goalTilt = THREE.MathUtils.clamp(goalTilt + dy * k * 0.6, -12 * RAD, 25 * RAD)
  velocity += (dx * k * 1000 / ms - velocity) * (1 - Math.exp(-ms / 19))
  last = e.timeStamp
})
const release = (e) => {
  fingers.delete(e.pointerId)
  pinch = 0
  if (fingers.size || mode !== 'drag') return
  // 停稳了再松手就不滑行
  speed = STILL || e.type === 'pointercancel' ? 0 : THREE.MathUtils.clamp(velocity * Math.max(0, 1 - Math.max(0, e.timeStamp - last - 12) / 40), -9, 9)
  mode = 'coast'
}
canvas.addEventListener('pointerup', release)
canvas.addEventListener('pointercancel', release)
const zoomBy = (ratio) => { goalZoom = THREE.MathUtils.clamp(goalZoom - Math.log(ratio) / Math.log(extent(0) / extent(1)), 0, 1) }
canvas.addEventListener('wheel', (e) => { e.preventDefault(); if (meta) zoomBy(Math.exp(THREE.MathUtils.clamp(e.deltaY, -280, 280) * 0.0028)) }, { passive: false })
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || !meta) return      // 浏览器自己的快捷键不拦
  const by = { ArrowLeft: -24, ArrowRight: 24 }[e.key]
  if (by && mode !== 'drag') {      // 按住会连发：目标最多领先 50°，松手就停
    goalTurn = turn + THREE.MathUtils.clamp((mode === 'spring' ? goalTurn - turn : 0) + by * RAD, -50 * RAD, 50 * RAD)
    mode = 'spring'
  } else if (e.key === 'ArrowUp') goalTilt = Math.min(25 * RAD, goalTilt + 6 * RAD)
  else if (e.key === 'ArrowDown') goalTilt = Math.max(-12 * RAD, goalTilt - 6 * RAD)
  else if (e.key === '+' || e.key === '=') goalZoom = Math.min(1, goalZoom + 0.17)
  else if (e.key === '-') goalZoom = Math.max(0, goalZoom - 0.17)
  else return
  e.preventDefault()
})
const resize = () => renderer.setSize(innerWidth, innerHeight, false)
addEventListener('resize', resize)
resize()

// ---------- 地面和背景
const floorUniforms = { uToModel: { value: new THREE.Matrix4() }, uFloor: { value: null }, uAxis: { value: new THREE.Vector2() }, uShadow: { value: new THREE.Vector4() }, uShadow2: { value: new THREE.Vector2() } }
const backUniforms = { uAspect: { value: 1 } }
const back = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material(BACK_VERTEX, BACK_FRAGMENT, backUniforms, { depthTest: false, depthWrite: false }))
back.frustumCulled = false
back.renderOrder = -10
scene.add(back)

// ---------- 下载：先画小的那份，再补特写
async function load() {
  say('正在准备…')
  NAME = query.get('model') || (await fetch(file('viewer.json')).then((r) => r.ok ? r.json() : {}).catch(() => ({}))).name || 'hero'
  base = await open(file(`${NAME}-base.bin`))
  meta = base.meta
  meta.tall = meta.top - meta.floor
  shared.uTall.value = meta.tall
  shared.uAxisZ.value = meta.neck[2]
  shared.uNeck.value = meta.neck[1]
  floorUniforms.uFloor.value = await texture(`${NAME}_floor.webp`, false)
  floorUniforms.uFloor.value.flipY = false
  floorUniforms.uFloor.value.generateMipmaps = false
  floorUniforms.uFloor.value.minFilter = THREE.LinearFilter
  floorUniforms.uAxis.value.set(...meta.axis)
  floorUniforms.uShadow.value.set(meta.shadow.along, meta.shadow.back, meta.shadow.across, meta.shadow.near)
  floorUniforms.uShadow2.value.set(meta.shadow.tan, 0)
  const floor = new THREE.Mesh(new THREE.CircleGeometry(2 * meta.tall, 72).rotateX(-Math.PI / 2), material(FLOOR_VERTEX, FLOOR_FRAGMENT, floorUniforms, { ...BLENDED, depthWrite: false }))
  floor.position.y = meta.floor
  floor.renderOrder = -9
  scene.add(floor)
  if (meta.guide) {
    const { n, k, long } = meta.guide
    sim = new HairSim(readGuide(meta.guide, base.bytes), n, k, long, meta.neck, 1.33 / meta.metres)
    guide = new THREE.DataTexture(sim.shift, k, n, THREE.RGBAFormat, THREE.FloatType)
    guide.needsUpdate = true
    shared.uGuide.value = guide
  }
  await Promise.all(meta.meshes.map(addMesh))
  buildStrands(null)
  level = 'base'
  frame()
  await renderer.compileAsync(scene, camera)
  say('')
  try {
    const full = await open(file(`${NAME}-full.bin`))
    if (full.meta.pair !== crc32(base.raw)) throw new Error('两个模型文件不是同一批')
    buildStrands(full)
    for (const swap of sharper) await swap()
    level = 'full'
  } catch (err) {
    failed = '特写版没下来，先用小的那份'
    console.warn(failed, err)
  }
}

let time = 0, slow = 0, failed = ''
function loop(t) {
  requestAnimationFrame(loop)
  const dt = Math.min((t - time) / 1000, 0.05)
  time = t
  if (level === 'none' || api.paused) return
  update(dt)
  renderer.render(scene, camera)
  // 跟不上就先减毛量。正式网站里应先降分辨率，再减毛
  slow = dt > 0.024 ? slow + 1 : Math.max(0, slow - 2)
  if (slow > 90 && quality > 0.36) { quality *= 0.7; slow = 0 }
}
requestAnimationFrame(loop)

/** 给 web_check.py 用的接口。接进正式网站后，在调试模式里照样挂一份，拍图、量帧时间、甩头测试就都能用 */
const api = window.__view = {
  paused: false,
  get ready() { return level === 'full' },
  /** 哪一步没成；空的就是没出错 */
  get failed() { return failed },
  get level() { return level },
  /** 角度用度，zoom 0 全身 1 脸。设完头发回到静止 */
  set(v) {
    mode = 'idle'; speed = swing = swingSpeed = lastSpeed = dragged = 0
    if ('turn' in v) turn = goalTurn = v.turn * RAD
    if ('tilt' in v) tilt = goalTilt = v.tilt * RAD
    if ('zoom' in v) zoom = goalZoom = v.zoom
    sim?.reset()
    if (guide) guide.needsUpdate = true
    this.tick(0)
  },
  /** 走一步并画出来；spin 是这一步里强行转多快（度每秒） */
  tick(dt, spin = 0) {
    dragged += spin * RAD * dt
    update(dt)
    renderer.render(scene, camera)
  },
  /** 等显卡真的画完 */
  finish() { renderer.getContext().readPixels(0, 0, 1, 1, 6408, 5121, new Uint8Array(4)) },
  stats: () => ({ 三角形万: Math.round(renderer.info.render.triangles / 1e4), 毛: Object.fromEntries(strands.map((s) => [s.name, s.geometry.instanceCount])), 发梢最远: sim ? +(sim.reach / meta.tall).toFixed(4) : 0, 头发睡了: !sim?.awake }),
}
load().catch((err) => {
  failed = `没找到或打不开 ${NAME} 的文件：${err.message}`
  console.error(failed, err)
  say('模型没加载出来，刷新再试一次')
})
