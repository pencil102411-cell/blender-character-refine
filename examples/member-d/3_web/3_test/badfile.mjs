import fs from 'fs'; import { open, load } from './web/mdec.js'
const rd = (n) => fs.readFileSync('web/' + n), base = rd('memberd-base.bin'), full = rd('memberd-full.bin')
const run = async (label, m) => { globalThis.fetch = async (n) => { const x = m[n]; return x === 404 ? { ok: false, status: 404 } : { ok: true, arrayBuffer: async () => new Uint8Array(x).buffer } }; try { await load('full'); console.log(label, '→ 正常打开') } catch (e) { console.log(label, '→', e.message) } }
const o = (b, f) => ({ 'memberd-base.bin': b, 'memberd-full.bin': f }), old = Buffer.from(base); old[4] = 1; const mix = Buffer.from(base); mix[mix.length - 5] ^= 1
await run('好文件', o(base, full)); await run('断在半路', o(base, full.subarray(0, 900000))); await run('404', o(404, full)); await run('错误页', o(Buffer.from('<!doctype html><html></html>'), full)); await run('旧版本', o(old, full)); await run('不配套', o(mix, full))
