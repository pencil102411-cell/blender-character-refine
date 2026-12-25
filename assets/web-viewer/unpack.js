// 解开 web_pack.py 写的模型文件。不碰 three 和页面，正式接进网站时放到 Web Worker 里跑（特写版要解 0.1–0.5 秒，放主线程会卡一下）。
const MAGIC = 'HERO', VERSION = 1

/** 先要 .gz，不行再要原文件。下载断在半路、服务器拿网页顶替、新旧文件混用，都在这里报错，不会画出一堆乱毛 */
export async function open(url) {
  const good = (data) => data.byteLength > 16 && String.fromCharCode(...new Uint8Array(data, 0, 4)) === MAGIC
  let data = null
  if (typeof DecompressionStream !== 'undefined') {
    try {
      const res = await fetch(url.replace(/(?=\?|$)/, '.gz'))
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const bytes = new Uint8Array(await res.arrayBuffer())
      // 有的服务器会自动加 Content-Encoding，浏览器已经解过了
      data = bytes[0] === 0x1f && bytes[1] === 0x8b ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : bytes.buffer
    } catch (err) {
      console.warn('压缩版不可用，改下原文件', url, err)
    }
  }
  if (!data || !good(data)) {
    const res = await fetch(url)
    if (!res.ok) throw new Error(`${url} HTTP ${res.status}`)
    data = await res.arrayBuffer()
  }
  if (!good(data)) throw new Error(`${url} 不是模型文件`)
  const view = new DataView(data)
  if (view.getUint32(4, true) !== VERSION) throw new Error(`${url} 版本不对`)
  if (view.getUint32(12, true) !== data.byteLength) throw new Error(`${url} 没下载完整`)
  const size = view.getUint32(8, true)
  return { meta: JSON.parse(new TextDecoder().decode(new Uint8Array(data, 16, size))), bytes: new Uint8Array(data, 16 + size), raw: new Uint8Array(data) }
}

export function crc32(bytes) {
  const table = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1
    return n
  })
  let c = -1
  for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 255] ^ (c >>> 8)
  return (c ^ -1) >>> 0
}

/** slot：[位置, 数量, 分量数, 位数]。每个分量一段，存的是和上一个的差，宽的按字节拆开、高位在前 */
export function unpack(bytes, [at, count, width, bits], signed = false) {
  const Type = { 8: signed ? Int8Array : Uint8Array, 16: signed ? Int16Array : Uint16Array, 32: Uint32Array }[bits]
  const out = new Type(count * width), size = bits / 8
  for (let c = 0; c < width; c++, at += count * size) {
    let v = 0
    for (let i = 0, o = c; i < count; i++, o += width) {
      let d = 0
      for (let b = 0; b < size; b++) d = (d << 8) | bytes[at + b * count + i]
      out[o] = v = (v + d) | 0
    }
  }
  return out
}

const map = (a, f) => {
  const out = new Float32Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = f(a[i], i)
  return out
}
/** 可见度存的是开方 */
const seen = (v) => (v / 252) ** 2

export function readMesh(m, bytes) {
  const vis = unpack(bytes, m.vis), n = m.vis[1]
  const v0 = new Float32Array(n * 4), v1 = new Float32Array(n * 4), sky = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 4; k++) {
      v0[i * 4 + k] = seen(vis[i * 9 + k])
      v1[i * 4 + k] = seen(vis[i * 9 + 4 + k])
    }
    sky[i] = seen(vis[i * 9 + 8])
  }
  return {
    position: map(unpack(bytes, m.pos), (v, i) => m.lo[i % 3] + v * m.step), normal: map(unpack(bytes, m.nor, true), (v) => v / 127),
    uv: map(unpack(bytes, m.uv), (v, i) => m.uv0[i % 2] + v / 65535 * m.uv1[i % 2]), v0, v1, sky, index: Uint32Array.from(unpack(bytes, m.idx)),
  }
}

/**
 * 一组毛写进整数贴图：一个点 4 个 32 位数，位置 3×16 位、8 个方位的可见度和天光各 8 位。
 * parts：先下的那份、特写补的那份，接在后面
 */
export function readStrands(m, parts, perRow = 128) {
  const { K, keys } = m, n = parts.reduce((sum, p) => sum + p.slots.root[1], 0), rows = Math.ceil(n / perRow)
  const points = new Uint32Array(rows * perRow * K * 4), colour = new Float32Array(n * 4), bind = new Float32Array(parts[0].slots.bind ? n * 4 : 0)
  let at = 0
  const x = [0, 0, 0], d = [0, 0, 0], v = new Uint32Array(9)
  for (const { slots, bytes } of parts) {
    const root = unpack(bytes, slots.root), bend = unpack(bytes, slots.bend, true), vis = unpack(bytes, slots.vis)
    const col = unpack(bytes, slots.col), rad = unpack(bytes, slots.rad), b = slots.bind && unpack(bytes, slots.bind)
    for (let i = 0; i < slots.root[1]; i++, at++) {
      for (let a = 0; a < 3; a++) {
        x[a] = root[i * 3 + a]
        d[a] = 0
        colour[at * 4 + a] = (col[i * 3 + a] / 255) ** 2 * m.colour[a]
      }
      colour[at * 4 + 3] = rad[i] / 255 * m.radius
      for (let j = 0, k = 0; j < K; j++) {
        if (j) for (let a = 0; a < 3; a++) x[a] += d[a] += bend[(i * (K - 1) + j - 1) * 3 + a]
        while (k < keys.length - 2 && j >= keys[k + 1]) k++
        const f = (j - keys[k]) / (keys[k + 1] - keys[k]), from = (i * keys.length + k) * 9
        for (let a = 0; a < 9; a++) v[a] = Math.round((vis[from + a] * (1 - f) + vis[from + 9 + a] * f) * 255 / 252)
        const o = (at * K + j) * 4
        points[o] = x[0] | x[1] << 16
        points[o + 1] = x[2] | v[8] << 16
        points[o + 2] = v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24
        points[o + 3] = v[4] | v[5] << 8 | v[6] << 16 | v[7] << 24
      }
      if (b) {
        bind[at * 4] = b[i * 5] + 1000 * b[i * 5 + 1]
        bind[at * 4 + 1] = b[i * 5 + 2]
        bind[at * 4 + 2] = b[i * 5 + 3] / 255
        bind[at * 4 + 3] = b[i * 5 + 4] / 255
      }
    }
  }
  return { n, rows, perRow, points, colour, bind }
}

export const readGuide = (g, bytes) => map(unpack(bytes, g.rest), (v, i) => g.lo[i % 3] + v * g.step)
