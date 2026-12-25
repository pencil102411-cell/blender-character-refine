// 头发物理自测：回位、坏输入、长时间随机、数值发散、耗时
import fs from 'fs'; import { HairSim } from './web/sim.js'
const b = fs.readFileSync('web/guide.bin'), ga = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), n = ga[0], k = ga[1], s = new HairSim(ga.slice(3, 3 + n * k * 3), n, k, undefined, ga[2]), R = Math.PI / 180
const far = () => { let w = 0, bad = 0; for (let i = 0; i < s.p.length; i++) { if (!Number.isFinite(s.p[i]) || !Number.isFinite(s.d[Math.min(i, s.d.length - 1)])) bad++; w = Math.max(w, Math.abs(s.p[i] - s.rest[i])) } return [w.toFixed(4), bad] }
const run = (sec, deg, f = 60) => { for (let t = 0; t < sec; t += 1 / f) s.step(1 / f, deg / f * R) }
console.log('根不在头皮的引导发', s.loose.length); run(.5, 500); console.log('急转中', far()); run(4, 0); console.log('停 4 秒后', far(), '休眠', !s.awake)
run(.3, 300); s.step(1 / 60, NaN); run(4, 0); console.log('喂 NaN 后', far(), '休眠', !s.awake); s.p[500] = NaN; s.awake = 1; run(.1, 50); console.log('坏点后', far()); run(3, 0)
let r = 1; for (let i = 0; i < 36000; i++) { r = (r * 48271) % 2147483647; s.step([1 / 60, 1 / 30, 1 / 144, .2, 0][r % 5], ((r / 2147483647) - .5) * .5) } console.log('随机 10 分钟', far()); run(5, 0); console.log('再停 5 秒', far(), '休眠', !s.awake)
let t = performance.now(); for (let i = 0; i < 600; i++) s.step(1 / 60, .05); console.log('每帧毫秒', ((performance.now() - t) / 600).toFixed(2))
