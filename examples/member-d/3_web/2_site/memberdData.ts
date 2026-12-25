// 成员D 的模型文件解码。文件由 blender/memberd/pack1.py 写出：每个分量单独一段、存和上一个的差，16 位的高低字节分开。
// 不碰 three 和页面，后台线程（memberdWorker.ts）和主线程都能跑。
import { loadPacked } from '../modules/loadPacked'

/** 在文件里的位置、数量、分量数、位数 */
type Slot = [at: number, count: number, width: number, bits: 8 | 16]
type Coat = Record<'root' | 'bend' | 'vis' | 'col' | 'rad', Slot> & { bind?: Slot }
interface CoatMeta { n: number; K: number; lo: number[]; step: number; tiers: number[]; keys: number[]; cm: number[]; rm: number[]; base: Coat }
type MeshSlots = Record<'pos' | 'idx' | 'nor' | 'uv' | 'kind' | 'sky' | 'v0' | 'v1', Slot> & { lo: number[]; step: number; lens: number }
interface HeadMeta extends Record<'pos' | 'idx' | 'nor' | 'uv' | 'tone' | 'lid' | 'v0' | 'v1', Slot> {
  lo: number[]; step: number; toneR: number[][]; lidR: number[][]
  groups: [start: number, count: number, part: number][]
  eyes: { c: number[]; iris: number }[]
  er: number; web: [number, number]; webs: Slot[]; names: string[]
}
interface BaseMeta {
  gpu: { lo: number[]; step: number; fur: number }
  head: HeadMeta; body: MeshSlots; chair: MeshSlots
  long: CoatMeta; bang: CoatMeta; fur: CoatMeta
  guide: { n: number; k: number; extra: number; lo: number[]; step: number; rest: Slot }
}
interface FullMeta { pair: number; body: MeshSlots; morph: [Slot, Slot]; long: Coat; bang: Coat; fur: Coat }

export interface MeshData { pos: Float32Array; nor: Float32Array; uv: Float32Array; kind: Float32Array; v0: Float32Array; v1: Float32Array; idx: Uint32Array; lens: number }
export interface HairData {
  /** 这次有几根、完整版一共几根、一根几个点、分几档 */
  n: number; all: number; K: number; tiers: number[]
  /** 整数贴图：每行 per 根，共 rows 行 */
  per: number; rows: number; pts: Uint32Array; lo: number[]; step: number
  col: Float32Array; rad: Float32Array; bind: Float32Array
}
export interface MemberData {
  level: 'base' | 'full'
  head: Pick<HeadMeta, 'groups' | 'eyes' | 'er' | 'web' | 'names'> & Record<'pos' | 'nor' | 'uv' | 'tone' | 'lid' | 'v0' | 'v1', Float32Array> & { idx: Uint32Array; webs: Float32Array[] }
  morph: { data: Float32Array; rows: number }
  body: MeshData; chair: MeshData
  /** 长发排在前 longN 根，后面是刘海，点存在同一张贴图里 */
  hair: HairData & { longN: number }
  fur: HairData
  guide: { n: number; k: number; longN: number; rest: Float32Array }
}

/** 文件版本，和 pack1.py 的 VER 一致 */
const VERSION = 2
/** 形变贴图的宽 */
export const MORPH_W = 1024

interface Pack<T> { meta: T; bytes: Uint8Array; raw: Uint8Array }
/** 文件头 16 字节：MEMD、版本、说明长度、总长度。下载断在半路、拿到错误页、新旧文件混用，都在这里报错，不会画出一堆乱毛 */
async function open<T>(url: string): Promise<Pack<T>> {
  const data = await loadPacked(url, 'MEMD')
  const view = new DataView(data)
  if (view.getUint32(4, true) !== VERSION) throw new Error(`${url} 版本不对`)
  if (view.getUint32(12, true) !== data.byteLength) throw new Error(`${url} 没下载完整`)
  const size = view.getUint32(8, true)
  return { meta: JSON.parse(new TextDecoder().decode(new Uint8Array(data, 16, size))) as T, bytes: new Uint8Array(data, 16 + size), raw: new Uint8Array(data) }
}

function crc32(bytes: Uint8Array) {
  const table = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1
    return n >>> 0
  })
  let c = -1
  for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 255] ^ (c >>> 8)
  return (c ^ -1) >>> 0
}

function unpack(bytes: Uint8Array, [at, count, width, bits]: Slot) {
  const out = bits === 16 ? new Uint16Array(count * width) : new Uint8Array(count * width)
  for (let c = 0; c < width; c++) {
    let v = 0
    const high = at
    if (bits === 16) at += count
    for (let i = 0, o = c; i < count; i++, o += width) {
      v += bits === 16 ? (bytes[high + i] << 8) | bytes[at + i] : bytes[at + i]
      out[o] = v
    }
    at += count
  }
  return out
}
type Ints = ArrayLike<number>
const signed = (a: Uint8Array | Uint16Array) => a instanceof Uint16Array ? new Int16Array(a.buffer) : new Int8Array(a.buffer)
const floats = (a: Ints, f: (v: number, i: number) => number) => {
  const out = new Float32Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = f(a[i], i)
  return out
}
const scaled = (a: Ints, k: number) => floats(a, (v) => v * k)
/** 可见度存的是开方，64 级 */
const seen = (a: Ints) => floats(a, (v) => (v / 252) ** 2)
const place = (a: Ints, lo: number[], step: number) => floats(a, (v, i) => lo[i % 3] + v * step)
const range = (a: Ints, [lo, size]: number[][], max: number) => floats(a, (v, i) => lo[i % 4] + (v / max) * size[i % 4])

function mesh(m: MeshSlots, bytes: Uint8Array): MeshData {
  const kinds = unpack(bytes, m.kind)
  const sky = unpack(bytes, m.sky)
  const kind = new Float32Array(kinds.length * 2)
  for (let i = 0; i < kinds.length; i++) {
    kind[i * 2] = kinds[i]
    kind[i * 2 + 1] = (sky[i] / 252) ** 2
  }
  return {
    lens: m.lens, kind, pos: place(unpack(bytes, m.pos), m.lo, m.step), nor: scaled(signed(unpack(bytes, m.nor)), 1 / 127),
    uv: scaled(unpack(bytes, m.uv), 1 / 65535), v0: seen(unpack(bytes, m.v0)), v1: seen(unpack(bytes, m.v1)), idx: Uint32Array.from(unpack(bytes, m.idx)),
  }
}

function head(m: HeadMeta, bytes: Uint8Array): MemberData['head'] {
  return {
    groups: m.groups, eyes: m.eyes, er: m.er, web: m.web, names: m.names,
    pos: place(unpack(bytes, m.pos), m.lo, m.step), nor: scaled(signed(unpack(bytes, m.nor)), 1e-3), uv: scaled(unpack(bytes, m.uv), 1 / 65535),
    tone: range(unpack(bytes, m.tone), m.toneR, 255), lid: range(unpack(bytes, m.lid), m.lidR, 65535),
    v0: seen(unpack(bytes, m.v0)), v1: seen(unpack(bytes, m.v1)), idx: Uint32Array.from(unpack(bytes, m.idx)),
    webs: m.webs.map((slot) => floats(unpack(bytes, slot), (v) => v * 2e-6 - 0.05)),
  }
}

/** 6 个表情的位置和法线变化，一行 1024 个点，共 12 层。只存了会动的点 */
function morphs(file: Pack<FullMeta> | null, points: number): MemberData['morph'] {
  const rows = Math.ceil(points / MORPH_W)
  const data = new Float32Array(MORPH_W * rows * 12 * 4)
  if (!file) return { data, rows }
  const id = unpack(file.bytes, file.meta.morph[0])
  const value = signed(unpack(file.bytes, file.meta.morph[1]))
  for (let i = 0; i < id.length; i++) {
    for (let k = 0; k < 12; k++) {
      const normal = k & 1
      const from = i * 36 + ((normal ? 6 : 0) + (k >> 1)) * 3
      const to = (k * rows * MORPH_W + id[i]) * 4
      for (let c = 0; c < 3; c++) data[to + c] = value[from + c] * (normal ? 1e-3 : 2e-6)
    }
  }
  return { data, rows }
}

interface CoatPart { slots: Coat; bytes: Uint8Array }
/** 把一层毛写进整数贴图的数组：影厅那批在前，特写补的接在后面。一个点 4 个 32 位数：位置 3×16 位、8 个方位的可见度和天光各 8 位 */
function fillCoat(m: CoatMeta, parts: CoatPart[], out: HairData, first: number) {
  const { K, keys } = m
  const { pts, col, rad, bind, lo, step } = out
  const nk = keys.length
  let at = first
  const x = [0, 0, 0], d = [0, 0, 0], v = new Uint32Array(9)
  for (const { slots, bytes } of parts) {
    const root = unpack(bytes, slots.root), bend = signed(unpack(bytes, slots.bend)), vis = unpack(bytes, slots.vis)
    const c4 = unpack(bytes, slots.col), r2 = unpack(bytes, slots.rad), b5 = slots.bind && unpack(bytes, slots.bind)
    for (let i = 0; i < slots.root[1]; i++, at++) {
      for (let a = 0; a < 3; a++) {
        x[a] = root[i * 3 + a]
        d[a] = 0
      }
      for (let j = 0, k = 0; j < K; j++) {
        if (j) {
          for (let a = 0; a < 3; a++) {
            d[a] += bend[(i * (K - 1) + j - 1) * 3 + a]
            x[a] += d[a]
          }
        }
        while (k < nk - 2 && j >= keys[k + 1]) k++
        const f = (j - keys[k]) / (keys[k + 1] - keys[k])
        const from = (i * nk + k) * 9
        for (let a = 0; a < 9; a++) v[a] = Math.round((vis[from + a] * (1 - f) + vis[from + 9 + a] * f) * 255 / 252)
        const g = (a: number) => Math.round((m.lo[a] + x[a] * m.step - lo[a]) / step)
        const o = (at * K + j) * 4
        pts[o] = g(0) | g(1) << 16
        pts[o + 1] = g(2) | v[8] << 16
        pts[o + 2] = v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24
        pts[o + 3] = v[4] | v[5] << 8 | v[6] << 16 | v[7] << 24
      }
      for (let a = 0; a < 3; a++) col[at * 4 + a] = c4[i * 4 + a] / 255 * m.cm[a]
      col[at * 4 + 3] = c4[i * 4 + 3] / 255
      rad[at * 4] = r2[i * 2] / 255 * m.rm[0]
      rad[at * 4 + 1] = r2[i * 2 + 1] / 255 * m.rm[1]
      if (!b5) continue
      bind[at * 4] = b5[i * 5] + 1000 * b5[i * 5 + 1]
      bind[at * 4 + 1] = b5[i * 5 + 2]
      bind[at * 4 + 2] = b5[i * 5 + 3] / 255
      bind[at * 4 + 3] = b5[i * 5 + 4] / 255
    }
  }
}
function newCoat(m: CoatMeta, n: number, per: number, lo: number[], step: number, bound: boolean): HairData {
  const rows = Math.ceil(n / per)
  return {
    n, all: m.n, K: m.K, tiers: m.tiers, per, rows, lo, step, pts: new Uint32Array(rows * per * m.K * 4),
    col: new Float32Array(n * 4), rad: new Float32Array(n * 4), bind: new Float32Array(bound ? n * 4 : 0),
  }
}

function assemble(base: Pack<BaseMeta>, full: Pack<FullMeta> | null): MemberData {
  const { meta, bytes } = base
  const parts = (key: 'long' | 'bang' | 'fur'): CoatPart[] => [{ slots: meta[key].base, bytes }, ...(full ? [{ slots: full.meta[key], bytes: full.bytes }] : [])]
  const count = (list: CoatPart[]) => list.reduce((sum, part) => sum + part.slots.root[1], 0)
  const long = parts('long'), bang = parts('bang'), furry = parts('fur')
  const longN = count(long)
  const hair = newCoat(meta.long, longN + count(bang), 128, meta.gpu.lo, meta.gpu.step, true)
  fillCoat(meta.long, long, hair, 0)
  fillCoat(meta.bang, bang, hair, longN)
  const fur = newCoat(meta.fur, count(furry), 256, meta.fur.lo, meta.gpu.fur, false)
  fillCoat(meta.fur, furry, fur, 0)
  const headData = head(meta.head, bytes)
  const g = meta.guide
  return {
    level: full ? 'full' : 'base', head: headData, morph: morphs(full, headData.pos.length / 3),
    body: full ? mesh(full.meta.body, full.bytes) : mesh(meta.body, bytes), chair: mesh(meta.chair, bytes),
    hair: { ...hair, longN }, fur, guide: { n: g.n, k: g.k, longN: g.extra, rest: place(unpack(bytes, g.rest), g.lo, g.step) },
  }
}

/** 先给影厅版（已经有了就跳过），要特写版的话再下补充包。两个文件不是同一批就报错 */
export async function* decodeMember(baseUrl: string, fullUrl: string | null, wantBase: boolean): AsyncGenerator<MemberData> {
  const base = await open<BaseMeta>(baseUrl)
  if (wantBase) yield assemble(base, null)
  if (!fullUrl) return
  const full = await open<FullMeta>(fullUrl)
  if (full.meta.pair !== crc32(base.raw)) throw new Error('两个模型文件不是同一批')
  yield assemble(base, full)
}

/** 解出来的数组都交给主线程，不复制 */
export function buffersOf(data: MemberData): ArrayBuffer[] {
  const found = new Set<ArrayBuffer>()
  const walk = (value: unknown) => {
    if (ArrayBuffer.isView(value)) found.add(value.buffer as ArrayBuffer)
    else if (value && typeof value === 'object') Object.values(value).forEach(walk)
  }
  walk(data)
  return [...found]
}
