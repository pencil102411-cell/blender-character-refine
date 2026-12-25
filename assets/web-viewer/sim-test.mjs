// 头发物理自测：node sim-test.mjs 名字-base.bin。急转后能不能回原位并休眠、喂坏数会不会炸、随机甩 10 分钟有没有坏点、每帧几毫秒
import fs from 'node:fs'
import { HairSim } from './hair-sim.js'
import { readGuide } from './unpack.js'

const raw = fs.readFileSync(process.argv[2]), view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), size = view.getUint32(8, true)
const meta = JSON.parse(raw.subarray(16, 16 + size).toString('utf8')), { n, k, long } = meta.guide ?? {}
if (!n) { console.log('这个模型没有会甩的长发，不用测'); process.exit(0) }
const sim = new HairSim(readGuide(meta.guide, new Uint8Array(raw.buffer, raw.byteOffset + 16 + size)), n, k, long, meta.neck, 1.33 / meta.metres)
let failed = false
const check = (ok, text) => { console.log(ok ? '通过' : '不对', text); failed ||= !ok }
const bad = () => sim.now.some((v) => !Number.isFinite(v)) || sim.shift.some((v) => !Number.isFinite(v))
const run = (seconds, degrees, fps = 60) => { for (let t = 0; t < seconds; t += 1 / fps) sim.step(1 / fps, degrees / fps * Math.PI / 180) }
const asleep = () => !sim.awake && sim.reach === 0

console.log(n, '根引导发，其中半空起头的', sim.loose.length)
run(0.5, 500); check(!bad() && sim.reach > 0.01 * (meta.top - meta.floor), `急转时甩开了 ${(sim.reach / (meta.top - meta.floor) * 100).toFixed(1)}% 身高`)
run(6, 0); check(asleep(), '停 6 秒回到原发型并休眠')
run(0.3, 300); sim.step(1 / 60, NaN); run(6, 0); check(!bad() && asleep(), '转角是坏数也能回来')
sim.now[500] = NaN; sim.awake = true; run(0.1, 50); check(!bad(), '点位坏了会自己复位')
run(3, 0)
let r = 1, wrong = 0
for (let i = 0; i < 36000; i++) {
  r = (r * 48271) % 2147483647
  sim.step([1 / 60, 1 / 30, 1 / 144, 0.2, 0][r % 5], (r / 2147483647 - 0.5) * 0.5)
  if (i % 600 === 0 && bad()) wrong++
}
check(!wrong, '忽快忽慢随机甩 10 分钟没有坏点')
run(6, 0); check(asleep(), '甩完还能回去')
const t = performance.now()
for (let i = 0; i < 600; i++) sim.step(1 / 60, 0.05)
const ms = (performance.now() - t) / 600
check(ms < 4, `每帧 ${ms.toFixed(2)} 毫秒`)
process.exit(failed ? 1 : 0)
