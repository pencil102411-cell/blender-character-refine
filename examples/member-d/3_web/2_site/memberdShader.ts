// 成员D 的着色器：脸、眼球、身体、椅子、毛发、摄影棚地面。参数是照 v3 渲染图拟合的（blender/memberd/）。
// 灯固定、人转动：每个点烘了 8 个方位的可见度，按灯相对人的方位插值（lightRing）。

/** 转头的支点（脖子根，模型坐标） */
const NECK = 'vec3(0.0, 0.285, -0.128)'

export const COMMON = /* glsl */ `
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler2D;
// uDir、uCam 都在模型坐标里（每帧在 CPU 上换算）；uCam 是镜头位置
uniform vec3 uDir[5];
uniform vec3 uCol[5];
uniform vec4 uVa[5];
uniform vec4 uVb[5];
uniform vec3 uAmb;
uniform float uExp;
uniform vec3 uCam;
uniform float uClay;   // 影厅的灰模透视：1 是素模
vec3 turn(vec3 v, vec4 q) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
// 8 个方位的可见度，按灯的方位插值
float ring(vec4 a, vec4 b, int i) { return dot(a, uVa[i]) + dot(b, uVb[i]); }
// 网站后期固定用 Khronos Neutral 色调映射，这里先做反变换，映射完正好是要的颜色
vec3 enc(vec3 c) {
  if (uClay > 0.001) { float g = dot(c, vec3(0.3, 0.6, 0.1)); c = mix(c, vec3(0.90, 0.95, 1.06) * (0.060 + 0.17 * g / (g + 0.10)), uClay); }
  c = clamp(c * uExp, 0.0, 0.94);
  float P = max(c.r, max(c.g, c.b));
  if (P > 0.76) {
    float k = 0.0576 / (1.0 - P) + 0.52, g = 1.0 - 1.0 / (0.15 * (k - P) + 1.0);
    c = max((c - P * g) / (1.0 - g), 0.0) * (k / P);
  }
  float m = min(c.r, min(c.g, c.b));
  return c + (m < 0.04 ? 0.4 * sqrt(m) - m : 0.04);
}
`

/** 转头和呼吸：脸、眼球、头发、身体都用同一套，接缝处不会错开 */
const LIVE = /* glsl */ `
uniform vec4 uHead;
uniform float uBreath;
uniform float uLift;   // 扭头、甩发时，头发和衣服在深度上错开多远
vec4 headTurn(float w) { return normalize(mix(vec4(0.0, 0.0, 0.0, 1.0), uHead, w)); }
vec3 breathe(vec3 p) {
  float chest = smoothstep(-0.05, 0.10, p.y) * (1.0 - smoothstep(0.18, 0.30, p.y)) * smoothstep(-0.18, -0.04, p.z);
  return p + uBreath * vec3(0.0, 0.0011 * smoothstep(-0.08, 0.22, p.y), 0.0016 * chest);
}
vec3 live(vec3 p, vec4 q) { return breathe(${NECK} + turn(p - ${NECK}, q)); }
// 脖子以上整个跟着头转，领子里过渡
float headWeight(float y) { return smoothstep(0.262, 0.297, y); }
// 头发搭在大衣上的部分不跟着头转，不然会扎进大衣里
float hairWeight(float y) { return smoothstep(0.205, 0.335, y); }
`

/** 高领毛衣（v3 是均匀的哑光黑加竖向罗纹）：u 是绕身体一圈的长度，隔远了罗纹自动淡掉，免得起摩尔纹 */
const KNIT = /* glsl */ `
vec3 knit(float u, float fw, inout vec3 n) {
  float r = u / 0.00105, k = smoothstep(0.55, 0.22, fw / 0.00105);
  r *= 6.28318;
  n = normalize(n + normalize(cross(vec3(0.0, 1.0, 0.0), n) + 1e-5) * sin(r) * 0.15 * k);
  return vec3(0.0215, 0.0205, 0.0212) * (1.0 + 0.08 * cos(r) * k);
}
`

const NOISE = /* glsl */ `
float h1(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float ns(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h1(i), h1(i + vec2(1, 0)), f.x), mix(h1(i + vec2(0, 1)), h1(i + vec2(1, 1)), f.x), f.y);
}
`

export const HEAD_VERTEX = COMMON + LIVE + /* glsl */ `
attribute vec4 tone; attribute vec4 lid; attribute vec4 v0; attribute vec4 v1;
uniform sampler2D uMorph; uniform int uRows; uniform float uW[6];
uniform vec2 uBlink; uniform float uSquint; uniform float uLidUp; uniform vec3 uEyeC[2];
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vTone; varying vec4 vA; varying vec4 vB; varying float vSky; varying vec3 vLid;
void main() {
  vLid = vec3(0.0, lid.z < -0.5 ? -1.0 : 0.0, 0.0);
  vec3 p = position, n = normal;
  ivec2 at = ivec2(gl_VertexID % 1024, gl_VertexID / 1024);
  for (int i = 0; i < 6; i++) if (uW[i] > 0.001) {
    p += uW[i] * texelFetch(uMorph, at + ivec2(0, 2 * i * uRows), 0).xyz;
    n += uW[i] * texelFetch(uMorph, at + ivec2(0, (2 * i + 1) * uRows), 0).xyz;
  }
  if (lid.z > 0.5) {   // 眼皮：绕眼球的横轴转下来
    int e = int(lid.z + 0.001) - 1;
    float b = uBlink[e];
    vLid = vec3(clamp((lid.z - float(e + 1)) * 2.0, 0.0, 1.0), clamp(b * 1.2 + uSquint * 0.3, 0.0, 1.0), (position.x - uEyeC[e].x) * sign(uEyeC[e].x) / 0.0105);
    float a = lid.x * clamp(b * 0.93 + uSquint * 0.3 - uLidUp * 0.55 * (1.0 - b), -0.25, 1.0) - lid.y * (b * 0.07 + uSquint * 0.16);
    vec3 c = uEyeC[e];
    vec4 q = vec4(sin(a * 0.5), 0.0, 0.0, cos(a * 0.5));
    p = c + turn(p - c, q);
    n = turn(n, q);
    n = normalize(mix(normalize(n), normalize(p - c), 0.92 * vLid.y * smoothstep(0.02, 0.3, vLid.x)));
  }
  vec4 q = headTurn(headWeight(position.y));
  p = live(p, q);
  vN = turn(n, q); vUv = uv; vTone = tone; vA = v0; vB = v1; vSky = lid.w; vP = p;
#ifndef KNIT_COLLAR
  // 头发甩开时会露出来的后颈：平时压在头发底下，按头发里的阴影画
  vTone.rgb *= mix(1.0, 0.10, smoothstep(-0.132, -0.146, position.z) * smoothstep(0.34, 0.31, position.y));
#endif
#ifdef PULL
  p += normalize(uCam - p) * PULL * max(1.0, 0.4 * length(uCam - p));   // 叠在脸上的贴片往镜头推一点点。不用 polygonOffset：侧对镜头的面会被推过头，穿到脸前面
#endif
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`

export const HEAD_FRAGMENT = COMMON + KNIT + /* glsl */ `
uniform sampler2D uMap;
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vTone; varying vec4 vA; varying vec4 vB; varying float vSky; varying vec3 vLid;
#ifndef CUT
#define CUT 0.004
#endif
void main() {
  vec3 n = normalize(vN), v = normalize(uCam - vP);
  if (dot(n, v) < 0.0 && !gl_FrontFacing) n = -n;
  // 眼皮合下来时，原图上的眼线和眼影贴在边上一起走；只有中间被拉长的那段换成平滑的眼影
  // 合到一半以上再补画：内侧浅、外侧深的眼影盖掉拉长的条纹，整条下缘补上睫毛线
  float shut = smoothstep(0.35, 0.95, vLid.y), lk = vLid.y * smoothstep(0.02, 0.2, vLid.x) * smoothstep(0.995, 0.8, vLid.x);
  vec3 a = texture2D(uMap, vUv, lk * 2.5).rgb;
  vec3 shadow = mix(vec3(0.33, 0.150, 0.128), vec3(0.075, 0.024, 0.024), smoothstep(-0.55, 0.95, vLid.z)) * mix(1.0, 0.62, smoothstep(0.35, 1.0, vLid.x));
  a = mix(a, shadow, shut * 0.85 * smoothstep(0.03, 0.45, vLid.x));
  a = mix(a, vec3(0.016, 0.009, 0.009), shut * smoothstep(0.90, 0.995, vLid.x) * smoothstep(-1.05, -0.5, vLid.z) * 0.95);
  float lip = smoothstep(2.6, 4.2, a.r / max(a.g, 0.004)), dark = smoothstep(0.03, 0.0, max(a.r, max(a.g, a.b)));
  a *= vTone.rgb;
#ifdef KNIT_COLLAR
  float ku = atan(vP.x, vP.z + 0.155) * 0.036;
  a = knit(ku, fwidth(ku), n) * 0.92;
  dark = 1.0;
#endif
  vec3 c = a * uAmb / 3.14159 * mix(vec3(vSky), vec3(1.0), 0.28);
  for (int i = 0; i < 5; i++) {
    vec3 l = uDir[i];
    float s = ring(vA, vB, i), nl = dot(n, l);
    vec3 w = vec3(0.22, 0.09, 0.06) * (1.0 - dark), d = clamp((nl + w) / (1.0 + w), 0.0, 1.0), hv = normalize(l + v);
    float nh = max(dot(n, hv), 0.0), vh = max(dot(v, hv), 0.0), k = 0.2;
    float D = k * k / (3.14159 * pow(nh * nh * (k * k - 1.0) + 1.0, 2.0)), F = 0.028 + 0.97 * pow(max(1.0 - vh, 0.0), 5.0);
    c += uCol[i] * vec3(0.985, 1.045, 1.06) * s * (a * d / 3.14159 + max(nl, 0.0) * D * F * 0.25 / max(0.25, dot(n, v)) * (1.0 - 0.8 * dark) * (1.0 - 0.6 * lip));
  }
  if (vTone.a < CUT) discard;
  gl_FragColor = vec4(enc(c), vTone.a);
}`

// 眼球在“跟着头转”的坐标系里算，uDir、uCam 换成那一套（memberd.ts 的 eyeUniforms）
export const EYE_VERTEX = COMMON + LIVE + /* glsl */ `
uniform vec3 uEyeC[2];
varying vec3 vD; varying vec3 vP;
void main() {
  vD = position;
  vP = uEyeC[EYE] + position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(live(vP, uHead), 1.0);
}`

export const EYE_FRAGMENT = COMMON + NOISE + /* glsl */ `
uniform sampler2D uSclera; uniform vec4 uGaze; uniform float uEyeR; uniform float uIris; uniform float uGlint;
varying vec3 vD; varying vec3 vP;
void main() {
  vec3 n = normalize(vD), v = normalize(uCam - vP);
  vec4 iq = vec4(-uGaze.xyz, uGaze.w);
  // 眼角的薄膜不在球面上：按正面投影落到球面再取颜色，虹膜不会被拉歪
  vec2 o = vD.xy / uEyeR;
  vec3 d = turn(vD.z > 0.0 ? vec3(o, sqrt(max(1.0 - dot(o, o), 0.0))) : n, iq), vv = turn(v, iq);
  float ri = uIris / uEyeR;
  // 角膜后面的虹膜平面：视线折射后落点
  vec3 rf = refract(-vv, d, 1.0 / 1.336);
  float zi = sqrt(1.0 - ri * ri) - 0.02;
  vec3 pd = d.z > 0.0 ? d + rf * max((d.z - zi) / max(-rf.z, 0.2), 0.0) : d;
  vec2 e = pd.xy / ri;
  float rr = length(e), an = atan(e.y, e.x);
  float fib = 0.62 * ns(vec2(an * 9.0, rr * 2.2)) + 0.38 * ns(vec2(an * 26.0, rr * 3.5 + 7.0));
  vec3 iris = mix(vec3(0.052, 0.027, 0.020), vec3(0.088, 0.047, 0.036), smoothstep(0.35, 0.8, rr)) * (0.70 + 0.34 * fib);
  iris = mix(iris, vec3(0.018, 0.010, 0.009), smoothstep(0.78, 1.0, rr)) * mix(0.62, 1.12, smoothstep(0.55, -0.75, e.y));
  iris = mix(vec3(0.007, 0.005, 0.005), iris, smoothstep(0.20, 0.52, rr));
  float ls = length(d.xy) / ri;
  vec2 st = vec2((vD.x / 0.00015 + 78.0) / 156.0, (24.0 - vD.y / 0.00015) / 78.0);
  vec3 white = texture2D(uSclera, vec2(clamp(st.x, 0.02, 0.98), (clamp(st.y, 0.02, 0.98) + float(EYE)) * 0.5)).rgb;
  float shade = clamp(dot(white, vec3(0.333)) / 0.115, 0.0, 1.0);
  shade = mix(shade * shade, shade, 0.35);
  vec3 a = mix(iris * mix(0.18, 1.0, shade), white, smoothstep(0.95, 1.06, ls));
  float li = uAmb.r / 3.14159 * 0.8;
  for (int i = 0; i < 5; i++) li += uCol[i].g * clamp(dot(vec3(0.0, 0.05, 1.0), uDir[i]) * 0.85 + 0.15, 0.0, 1.0) / 3.14159 * (i == 0 ? 0.8 : 0.9);
  vec3 cn = normalize(mix(n, normalize(turn(vec3(e * 0.42, 1.0), uGaze)), smoothstep(1.2, 0.9, ls))), rl = reflect(-v, cn);
  vec3 c = a * li + vec3(0.80) * uGlint * smoothstep(0.9974, 0.99992, dot(rl, normalize(vec3(0.24, 0.15 - 1.5 * clamp(uGaze.x * 2.0, 0.0, 0.3), 0.958))));
  c += uCol[0] * (0.018 * pow(max(dot(rl, uDir[0]), 0.0), 40.0)) * shade;
  gl_FragColor = vec4(enc(c), 1.0);
}`

// 毛发：一根是一条面片，点从整数贴图里取。K 每根几个点，PER 贴图每行几根，SUB 每段再细分几下；
// STILL 是皮草（不跟引导发），BANG 是刘海（半透明）
export const HAIR_VERTEX = COMMON + LIVE + /* glsl */ `
attribute vec4 hcol; attribute vec4 hrad; attribute vec4 bind;
uniform highp sampler2D uGuide; uniform vec4 uComb; uniform vec3 uCombDir; uniform vec4 uShade; uniform usampler2D uPts; uniform vec3 uLo; uniform float uStep; uniform float uPx; uniform float uThick; uniform int uFirst;
uniform vec4 uHK; uniform vec4 uHP; uniform vec4 uHQ; uniform vec4 uHS; uniform float uHG[5]; uniform float uHC;
varying vec3 vLit; varying float vCov; varying float vX; flat varying float vId; varying float vEdge;
#ifdef STILL
#define TAPER (1.0 - 0.92 * s * s)
#define VAR 0.14
#define ROOT (s < 0.55 ? mix(0.22, 1.0, s / 0.55) : mix(1.0, 1.45, (s - 0.55) / 0.45))
#define SHINE 1.0
#define VOL(p) normalize(vec3(p.x, 0.0, p.z + 0.10))
uniform float uSwing;
// 皮草整体轻摆：毛尖绕身体落后一点，毛根不动
vec3 sway(vec3 r, int j) { float s = float(j) / float(K - 1); return uSwing * s * s * vec3(r.z + 0.10, 0.0, -r.x); }
#else
#define TAPER (1.0 - 0.55 * s * s * s - 0.40 * smoothstep(0.86, 1.0, s))
#define VAR 0.16
// 发根：颜色从一成亮起，反光也从根部慢慢出来（和 v3 材质同一条曲线）
#define ROOT mix(mix(0.10, 0.36, crown), 1.0, clamp(s / hrad.y, 0.0, 1.0))
#define SHINE mix(0.09, 1.0, clamp((s / hrad.y - 0.3) / 0.7, 0.0, 1.0))
// 头发整体当成一个有体积的面：光在发丝间来回散射后，明暗跟着头形走
#define VOL(p) normalize(vec3(p.x, p.y - min(p.y, 0.40), p.z + 0.10))
vec3 sway(vec3 r, int j) {
  int b = int((bind.x + 0.5) / 1000.0), a = int(bind.x + 0.5) - 1000 * b, c = int(bind.y + 0.5);
  vec3 d = bind.z * texelFetch(uGuide, ivec2(j, a), 0).xyz + bind.w * texelFetch(uGuide, ivec2(j, b), 0).xyz + (1.0 - bind.z - bind.w) * texelFetch(uGuide, ivec2(j, c), 0).xyz;
#ifndef BANG
  d *= 1.0 - 0.8 * smoothstep(0.33, 0.45, r.y);   // 长发贴着头皮的那段不会在头上滑：越靠近头顶摆得越少，分缝两边根的远近不同也不会被拉开
#endif
  return d;
}
#endif
uvec4 raw(int i, int j) { return texelFetch(uPts, ivec2((i % PER) * K + j, i / PER), 0); }
vec3 pos(uvec4 t, int j) { vec3 r = uLo + uStep * vec3(float(t.x & 65535u), float(t.x >> 16), float(t.y & 65535u)); return r + sway(r, j); }
vec3 at(int i, int j) { return pos(raw(i, j), j); }
void vis9(uvec4 t, out vec4 a, out vec4 b, out float sky) {
  a = vec4(t.z & 255u, (t.z >> 8) & 255u, (t.z >> 16) & 255u, t.z >> 24) / 255.0;
  b = vec4(t.w & 255u, (t.w >> 8) & 255u, (t.w >> 16) & 255u, t.w >> 24) / 255.0;
  sky = float((t.y >> 16) & 255u) / 255.0;
  a *= a; b *= b; sky *= sky;
}
void main() {
  int i = gl_InstanceID + uFirst;
  vec4 a, b;
  float sky;
#ifdef SUB
  int j = min(int(position.y + 0.001), K - 2);
  float f = position.y - float(j);
  uvec4 t = raw(i, j), t2 = raw(i, j + 1);
  vec4 a2, b2;
  float sky2;
  vis9(t, a, b, sky); vis9(t2, a2, b2, sky2);
  a = mix(a, a2, f); b = mix(b, b2, f); sky = mix(sky, sky2, f);
  vec3 p1 = pos(t, j), p2 = pos(t2, j + 1), p0 = j > 0 ? at(i, j - 1) : 2.0 * p1 - p2, p3 = j < K - 2 ? at(i, j + 2) : 2.0 * p2 - p1;
  vec3 m1 = 0.5 * (p2 - p0), m2 = 0.5 * (p3 - p1), q3 = 2.0 * (p1 - p2) + m1 + m2, q2 = 3.0 * (p2 - p1) - 2.0 * m1 - m2;
  vec3 p = p1 + f * (m1 + f * (q2 + f * q3)), T = normalize(m1 + f * (2.0 * q2 + 3.0 * f * q3) + 1e-7);
#else
  int j = int(position.y + 0.5);
  uvec4 t = raw(i, j);
  vec3 p = pos(t, j);
  vis9(t, a, b, sky);
  vec3 T = normalize(at(i, min(j + 1, K - 1)) - at(i, max(j - 1, 0)) + 1e-7);
#endif
  float s = position.y / float(K - 1), calm = 0.0;
  vec3 O = VOL(p);
#ifdef STILL
  p = breathe(p);
  a = max(a, 0.09); b = max(b, 0.09); sky = max(sky, 0.25);   // 压在下面的毛不比内衬更黑
#else
  // 头顶被墨镜压住的那一小片，发根原本是黑的；墨镜拿走后提亮，和旁边接上
  float crown = smoothstep(0.435, 0.45, p.y) * smoothstep(-0.125, -0.105, p.z) * smoothstep(0.01, 0.035, uShade.z);
  a = max(a, 0.35 * crown); b = max(b, 0.35 * crown); sky = max(sky, 0.5 * crown);
  vec4 q = headTurn(hairWeight(p.y));
  p = live(p, q); T = turn(T, q); O = turn(O, q);
  if (uComb.w > 0.001) {   // 指尖划过的地方，发丝往两边让开；压在里面的让得少
    vec3 o = p - uComb.xyz, side = normalize(cross(vec3(0.0, 1.0, 0.0), uCombDir));
    float deep = dot(o, uCombDir), x = dot(o, side), y = length(o - deep * uCombDir - x * side);
    float k = uComb.w * exp(-x * x / 0.0009 - y * y / 0.0045) * (1.0 - smoothstep(0.015, 0.06, deep)) * smoothstep(0.0, 0.3, s);
    // 贴着脸和领口的、搭在肩上的头发薄，让多了会露出底下的衣服
    float hug = (1.0 - smoothstep(0.048, 0.072, abs(p.x))) * (1.0 - smoothstep(0.382, 0.4, p.y));
    k *= (1.0 - 0.6 * hug) * mix(0.55, 1.0, smoothstep(0.24, 0.31, p.y));
    p += k * (side * x / (abs(x) + 0.003) * 0.024 - uCombDir * 0.006);
    calm = hug * min(uComb.w * 4.0 * exp(-(x * x + y * y) / 0.006), 1.0);   // 耳边拨开后露出来的里层短发，逆光会亮成白的，压一压
  }
#endif
  vec3 v = uCam - p;
  float dist = length(v);
  v /= dist;
  float wide = hrad.x * uThick * TAPER, drawn = max(wide, dist * uPx * 0.5);
  vCov = clamp(wide / drawn * 1.1, 0.0, 1.0);
#ifdef BANG
  vCov *= 0.84 * (1.0 - 0.8 * smoothstep(0.70, 1.0, s));   // 刘海薄一点、发梢化开，透出额头和眉毛
#endif
  vEdge = uHQ.y * smoothstep(1.2, 5.0, 2.0 * drawn / (dist * uPx));   // 边缘压暗只在发丝够粗时给，细了会变织纹
  p += normalize(cross(T, v) + 1e-6) * position.x * drawn;
  float rnd = 0.5 + (hcol.w - 0.5) * uHQ.x, shine = SHINE;
  vec3 tint = pow(hcol.rgb, vec3(uHP.w)) * vec3(0.97, 1.0, 1.02) * (1.0 + VAR * (2.0 * rnd - 1.0)) * ROOT;
  float tv = dot(T, v), sv = sqrt(max(1.0 - tv * tv, 0.0)), rim = pow(max(1.0 - abs(dot(O, v)), 0.0), 3.0) * uHQ.w;
  vec3 c = tint * uAmb / 3.14159 * pow(sky, uHP.y) * uHK.x;
  for (int k = 0; k < 5; k++) {
    vec3 l = uDir[k];
    float vis = ring(a, b, k), tl = dot(T, l), sl = sqrt(max(1.0 - tl * tl, 0.0));
    float th = asin(clamp(tl, -1.0, 1.0)) + asin(clamp(tv, -1.0, 1.0)), cphi = clamp(dot(normalize(l - tl * T + 1e-5), normalize(v - tv * T + 1e-5)), -1.0, 1.0);
    float ts = th - uHS.x + (rnd - 0.5) * 0.08;
    float R = exp(-ts * ts / (uHS.z * uHQ.z)) * sqrt(max(0.5 + 0.5 * cphi, 0.0)), TT = exp(-th * th / uHS.w) * pow(max(0.5 - 0.5 * cphi, 0.0), uHS.y);
    vec3 dif = tint * sl * (0.72 + 0.28 * cphi) * (0.34 * pow(max(0.5 + 0.5 * dot(O, l), 0.0), uHP.x) + rim * vis);
    c += uCol[k] * uHG[k] * (dif * uHK.y + vec3(0.055) * shine * R * sl * pow(vis, uHP.z) * uHK.z + pow(tint, vec3(0.6)) * TT * 0.35 * vis * uHK.w);
  }
  float hl = max(c.r, max(c.g, c.b)) / mix(uHC, 0.2, calm);
  c /= sqrt(sqrt(1.0 + hl * hl * hl * hl));   // 最亮处慢慢收住，逆光的发梢不会变成白点
  vLit = c; vX = position.x; vId = hcol.w;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
#if !defined(STILL) && !defined(BANG)
  // 扭头、甩发时搭在肩上的头发会蹭进大衣：深度上朝镜头提一点，屏幕上的位置不变。身体另一侧的不提，免得透过肩膀露出来
  float side = dot(normalize(vec3(p.x, 0.0, p.z + 0.10) + 1e-5), v);
  float lift = uLift * smoothstep(0.305, 0.265, p.y) * smoothstep(-0.55, -0.15, side);
  vec4 near = projectionMatrix * modelViewMatrix * vec4(p + v * lift, 1.0);
  gl_Position.z = near.z / near.w * gl_Position.w;
#endif
}`

export const HAIR_FRAGMENT = COMMON + /* glsl */ `
varying vec3 vLit; varying float vCov; varying float vX; flat varying float vId; varying float vEdge;
void main() {
  float a = vCov;
#ifndef BANG
  // 写深度，不能半透明。细到不足一个像素的发丝按概率整根画或不画：多根叠在一起会真的变密，不会总盖住同一批采样点
  if (vCov * 1.15 < fract(vId * 91.73 + 0.37)) discard;
  a = 1.0;
#endif
  gl_FragColor = vec4(enc(vLit * (1.0 - vEdge * vX * vX)), a);
}`

// 身体、衣服、内衬、小件和椅子（kind：0 贴图身体 1 头发垫层 2 皮草内衬 3 金属 4 珍珠 5 红镜片 6 木头 7 帆布）
export const BODY_VERTEX = COMMON + LIVE + /* glsl */ `
attribute vec2 kind; attribute vec4 v0; attribute vec4 v1;
uniform float uPx;
#ifndef CHAIR
uniform vec4 uEar[2];   // 耳坠：左右各一个单摆，绕链子顶端转
uniform vec4 uShade;    // 墨镜（memberdActs.ts）：往下翻的角度、上移、前移、镜腿收拢几成
#endif
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vA; varying vec4 vB; varying float vSky; flat varying int vK;
void main() {
  vK = int(kind.x + 0.5);
  vN = normal; vP = position; vUv = uv; vA = v0; vB = v1;
  vSky = vK == 3 || vK == 4 ? max(kind.y, 0.85) : vK == 2 ? max(kind.y, 0.35) : kind.y;
  if (vK == 2) { vA = max(vA, 0.16); vB = max(vB, 0.16); }
#ifndef CHAIR
  if ((vK == 3 || vK == 4) && vP.y < 0.3612 && abs(vP.x) > 0.04) {
    int e = vP.x > 0.0 ? 0 : 1;
    vec3 c = vec3(e == 0 ? 0.0453 : -0.0454, 0.3612, e == 0 ? -0.1186 : -0.1172);
    vP = c + turn(vP - c, uEar[e]); vN = turn(vN, uEar[e]);
  }
  if (vK >= 3 && position.y > 0.38) {
    vec3 c = vec3(0.0, 0.4762, -0.0835), o = vP - c;
    // 镜腿在头顶时撑开在头发外面，戴上后往里收、往上抬，搭到耳朵上
    float leg = max(dot(o.yz + vec2(0.0024, 0.0027), vec2(-0.838, -0.545)), 0.0) * smoothstep(0.046, 0.049, abs(o.x)) * uShade.w;
    o += leg * vec3(-0.15 * sign(o.x), 0.21 * vec2(0.545, -0.838));
    vec2 r = vec2(cos(uShade.x), sin(uShade.x));
    vP = c + vec3(o.x, o.y * r.x - o.z * r.y + uShade.y, o.z * r.x + o.y * r.y + uShade.z);
    vN = vec3(vN.x, vN.y * r.x - vN.z * r.y, vN.z * r.x + vN.y * r.y);
  }
  vec4 q = headTurn(vK >= 3 ? 1.0 : vK == 2 ? 0.0 : vK == 1 ? hairWeight(position.y) : headWeight(position.y));
  vP = live(vP, q); vN = turn(vN, q);
#endif
  // 金属细件（镜框、耳链）远看不足一个像素会断成虚线，按距离保住最小粗细
  if (vK == 3) vP += normalize(vN) * clamp(length(uCam - vP) * uPx * 0.55 - 0.0004, 0.0, 0.0012);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(vP, 1.0);
#ifndef CHAIR
  if (vK == 0 || vK == 2) {   // 脖子边的衣领上方是下颌，头发不能往前提，改成衣领往后让；胸口中间不动
    float under = uLift * smoothstep(0.115, 0.085, abs(position.x)) * smoothstep(0.17, 0.22, position.y) * (vK == 0 ? smoothstep(0.036, 0.046, abs(position.x)) : 1.0);
    vec4 back = projectionMatrix * modelViewMatrix * vec4(vP + normalize(vP - uCam) * under, 1.0);
    gl_Position.z = back.z / back.w * gl_Position.w;
  }
#endif
}`

export const BODY_FRAGMENT = COMMON + KNIT + NOISE + /* glsl */ `
#ifndef LENS
#define LENS 0
#endif
uniform sampler2D uBCol; uniform sampler2D uBNrm; uniform sampler2D uBRgh;
varying vec3 vN; varying vec3 vP; varying vec2 vUv; varying vec4 vA; varying vec4 vB; varying float vSky; flat varying int vK;
void main() {
#if LENS == 1
  gl_FragColor = vec4(mix(vec3(0.19, 0.020, 0.025), vec3(0.55), uClay), 1.0);   // 镜片第一遍：把后面的颜色滤成红的（相乘）
#else
  float fk = fwidth(vP.x);   // 求导放在最前面：写进分支里结果没有定义
  vec3 gx = dFdx(vN), gy = dFdy(vN), n = normalize(vN), v = normalize(uCam - vP), a = vec3(0.12, 0.108, 0.115);
  float ro = 0.75, me = 0.0, f0 = 0.035, leg = 0.0, vBump = 0.0;
#ifdef CHAIR
  vec2 fuv = fwidth(vUv);
  if (vK == 6) {   // 深色胡桃木：木纹顺着木条走
    float grain = ns(vec2(vUv.x * 14.0, vUv.y * 420.0)) * 0.6 + ns(vec2(vUv.x * 40.0 + 9.0, vUv.y * 1500.0)) * 0.4;
    grain = mix(grain, 0.5, smoothstep(0.0008, 0.003, fuv.y));
    a = mix(vec3(0.021, 0.011, 0.0065), vec3(0.074, 0.036, 0.019), grain); ro = 0.78 - 0.12 * grain; f0 = 0.035;   // 太光滑的话，窄边擦着光会亮成一条白线
  } else if (vK == 7) {   // 黑帆布：平纹，隔远了淡掉
    vec2 w = vUv / 0.0016 * 6.28318;
    float k = smoothstep(0.5, 0.2, max(fuv.x, fuv.y) / 0.0016);
    a = vec3(0.0165, 0.0155, 0.0165) * (1.0 + 0.35 * k * sin(w.x) * sin(w.y)); ro = 0.92; f0 = 0.025;
  } else { a = vec3(0.62, 0.44, 0.24); ro = 0.34; me = 1.0; }
#else
  vec3 nm = texture2D(uBNrm, vUv).rgb * 2.0 - 1.0, mx = dFdx(nm), my = dFdy(nm);
  if (vK == 0) {
    vBump = min(0.6 * (dot(mx, mx) + dot(my, my)), 0.5);
    a = texture2D(uBCol, vUv).rgb;
    n = normalize(n + nm);
    vec3 q = texture2D(uBRgh, vUv).rgb;
    ro = q.r; me = q.g; leg = q.b;
    if (me < 0.3) ro = min(ro + 0.10 * smoothstep(-0.12, -0.20, vP.y), 1.0);   // 靴子哑一点
  } else if (vK == 2) { a = vec3(0.030, 0.027, 0.030); ro = 0.95; f0 = 0.004; }
  else if (vK == 3) { a = vec3(0.65, 0.50, 0.38); ro = 0.28; me = 1.0; }
  else if (vK == 1 && vP.y > 0.43) {   // 头顶的发根底色：墨镜摘下来会露出那两小块
    a = vec3(0.105, 0.107, 0.115) * (0.55 + 0.9 * ns(vec2(atan(vP.x, vP.z + 0.13) * 90.0, vP.y * 60.0))); ro = 0.95; f0 = 0.01;
  }
  else if (vK == 4) {
    float e = 1.0 - abs(dot(n, v));
    a = mix(vec3(0.60, 0.55, 0.53), vec3(0.56, 0.45, 0.49), smoothstep(0.0, 0.4, e));
    a = mix(a, vec3(0.30, 0.40, 0.42), smoothstep(0.4, 0.95, e)); ro = 0.17; f0 = 0.05;
  } else if (vK == 5) { a = vec3(0.030, 0.0006, 0.0012); ro = 0.10; f0 = 0.03; }
  if (vK == 0 && vP.y > 0.03 && abs(vP.x) < 0.10 && max(a.r, max(a.g, a.b)) < 0.06) {   // 毛衣胸口
    n = normalize(vN); a = knit(vP.x, fk, n) * 0.62; ro = 0.95; me = 0.0; f0 = 0.015;
  }
#endif
  // 裙口、衣服里面的死角：从背面看到的外皮和涂黑的内壁都当成黑洞，不受光
  float hole = (vK == 1 && vP.y <= 0.43) || (vK != 1 && vK != 3 && vK != 4 && !gl_FrontFacing) ? 1.0 : vK == 0 ? smoothstep(0.88, 0.93, ro) * smoothstep(0.016, 0.009, max(a.r, max(a.g, a.b))) : 0.0;
  f0 = mix(f0, 0.008, hole);
  if (hole > 0.99) { a = vec3(0.006, 0.005, 0.006); ro = 0.9; me = 0.0; leg = 0.0; }
  if (dot(n, v) < 0.0 && !gl_FrontFacing) n = -n;
  float va = min(0.5 * (dot(gx, gx) + dot(gy, gy)), 1.0) + vBump;
  bool skin = vK == 0 && a.r > 0.30 && a.r - a.b > 0.09 && ro > 0.36 && me < 0.3;
  vec3 w = skin ? vec3(0.22, 0.09, 0.06) : vec3(0.0);
  float nv = max(dot(n, v), 0.0), k = ro * ro;
  k = max(sqrt(min(k * k + min(va, vK == 3 ? 0.16 : 0.22), 1.0)), 0.02);
  if (skin) { k = 0.2; f0 = 0.028; }
  a *= mix(1.0, mix(0.45, 1.12, smoothstep(0.1, 0.95, nv)), leg);   // 丝袜：侧着看更密更黑，正对着透出肤色
  vec3 F0 = mix(vec3(f0), a, me), dif = a * (1.0 - me), c = dif * uAmb / 3.14159 * mix(vSky, 1.0, 0.15);
  // 环境反光：上亮下暗的灰棚
  vec3 rl = reflect(-v, n);
  c += uAmb / 3.14159 * (vK == 3 || vK == 4 ? 1.08 + 0.12 * rl.y : 0.55 + 0.45 * rl.y) * vSky
    * (F0 * (me > 0.5 || vK == 4 ? 1.0 : 1.0 - 0.6 * ro) + (max(vec3(1.0 - 0.45 * ro), F0) - F0) * pow(max(1.0 - nv, 0.0), 4.0) * (1.0 - 0.9 * hole));
  for (int i = 0; i < 5; i++) {
    vec3 l = uDir[i];
    float s = ring(vA, vB, i), nl = dot(n, l);
    vec3 d = clamp((nl + w) / (1.0 + w), 0.0, 1.0), hv = normalize(l + v);
    nl = max(nl, 0.0);
    float nh = max(dot(n, hv), 0.0), vh = max(dot(v, hv), 0.0), D = k * k / (3.14159 * pow(nh * nh * (k * k - 1.0) + 1.0, 2.0));
    float g = nl + sqrt(k * k + (1.0 - k * k) * nl * nl), h = nv + sqrt(k * k + (1.0 - k * k) * nv * nv);
    c += uCol[i] * s * (dif * d / 3.14159 + nl * D / max(g * h, 1e-4) * (F0 + (1.0 - F0) * pow(max(1.0 - vh, 0.0), 5.0)));
  }
#if LENS == 2
  c *= uExp * (1.0 - 0.9 * uClay);
  gl_FragColor = vec4(c * min(1.0, 0.9 / max(max(c.r, max(c.g, c.b)), 1e-4)), 1.0);   // 镜片第二遍：叠加自己的反光，封顶，免得后期泛光炸开
#else
  gl_FragColor = vec4(enc(c), 1.0);
#endif
#endif
}`

/** 摄影棚地面。影子图里 8 个方位各一张，存在“顺着光往外”的坐标里，灯转到两个方位之间时两张混合，影子不会重影 */
export const FLOOR_VERTEX = /* glsl */ `
uniform mat4 uToModel;
varying vec3 vM; varying vec2 vW;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xz;
  vM = (uToModel * w).xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`
/** 脚下的影子（memberd_floor.webp）：floorCast 是灯投下的影子，floorNear 是接触阴影。m 是地面上的点、l 是灯的方向，都在模型坐标里 */
export const FLOOR_SHADE = /* glsl */ `
uniform sampler2D uFloor;
float floorTile(int k, vec2 q) {
  vec2 st = vec2((q.x + 0.45) / 2.5, q.y / 1.1 + 0.5), e = min(st, 1.0 - st);
  if (min(e.x, e.y) <= 0.0) return 1.0;
  float s = texture2D(uFloor, vec2(clamp(st.x * 160.0, 0.5, 159.5) / 288.0, (float(k) * 64.0 + clamp(st.y * 64.0, 0.5, 63.5)) / 512.0)).r;
  return mix(1.0, s, smoothstep(0.0, 0.08, min(e.x, e.y)));
}
float floorCast(vec3 m, vec3 l) {
  float flat_ = length(l.xz), t = atan(l.x, l.z) / 0.785398;
  if (t < 0.0) t += 8.0;
  int k = int(floor(t)) & 7;
  // 影子图按 30° 仰角烘的，别的仰角按比例拉长缩短
  vec2 h = l.zx / flat_, q = vec2(-dot(m.zx, h) * (l.y / flat_) / 0.57735, m.x * h.x - m.z * h.y);
  return mix(floorTile(k, q), floorTile((k + 1) & 7, q), fract(t));
}
float floorNear(vec3 m) {
  vec2 g = m.zx / 1.8 + 0.5, e = min(g, 1.0 - g);
  return mix(1.0, texture2D(uFloor, vec2(160.0 + clamp(g.x * 128.0, 0.5, 127.5), clamp(g.y * 128.0, 0.5, 127.5)) / vec2(288.0, 512.0)).r, smoothstep(0.0, 0.1, min(e.x, e.y)));
}
`

export const FLOOR_FRAGMENT = COMMON + FLOOR_SHADE + /* glsl */ `
varying vec3 vM; varying vec2 vW;
void main() {
  float r = length(vW), ao = floorNear(vM);
  vec3 light = uAmb / 3.14159 * ao;
  for (int i = 0; i < 5; i++) if (uDir[i].y > 0.02) light += uCol[i] * uDir[i].y / 3.14159 * floorCast(vM, uDir[i]);
  vec3 c = vec3(0.108, 0.086, 0.069) * light * ao * mix(0.03, 1.0, exp(-r * r * 1.9));
  gl_FragColor = vec4(enc(c), 1.0 - smoothstep(0.75, 1.9, r));
}`

/** 摄影棚背景：四周暗，人背后一片暖灰的光 */
export const BACKDROP_VERTEX = /* glsl */ `
varying vec2 vS;
void main() { vS = position.xy; gl_Position = vec4(position.xy, 1.0, 1.0); }`
export const BACKDROP_FRAGMENT = COMMON + /* glsl */ `
uniform float uAspect; uniform float uLevel;
varying vec2 vS;
void main() {
  vec2 d = vec2(vS.x * uAspect, vS.y - 0.12) / vec2(1.15, 1.0);
  gl_FragColor = vec4(enc(mix(vec3(0.0052, 0.0046, 0.0044), vec3(0.030, 0.0255, 0.0225), exp(-dot(d, d) * 1.1)) * uLevel), 1.0);
}`

/** 灯在模型坐标里的方向 → 8 个方位的插值权重 */
export function lightRing(x: number, z: number, a: { set(x: number, y: number, z: number, w: number): void }, b: { set(x: number, y: number, z: number, w: number): void }) {
  let t = Math.atan2(x, z) / (Math.PI / 4)
  if (t < 0) t += 8
  const i = Math.floor(t) & 7, f = t - Math.floor(t)
  const w = [0, 0, 0, 0, 0, 0, 0, 0]
  w[i] = 1 - f
  w[(i + 1) & 7] += f
  a.set(w[0], w[1], w[2], w[3])
  b.set(w[4], w[5], w[6], w[7])
}
