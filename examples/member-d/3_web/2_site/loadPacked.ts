/** 下载模型数据：先要 .gz，不行再要原文件。magic 是文件头四个字母，用来识别服务器拿网页顶替的情况。单独一个文件：后台线程也用它 */
export async function loadPacked(url: string, magic: 'glTF' | 'LAMB' | 'MEMD'): Promise<ArrayBuffer> {
  const valid = (data: ArrayBuffer) => data.byteLength > 8 && String.fromCharCode(...new Uint8Array(data, 0, 4)) === magic
  if (typeof DecompressionStream !== 'undefined') {
    try {
      const res = await fetch(url.replace(/(?=\?|$)/, '.gz'))   // 网址后面可能带 ?v=
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const bytes = new Uint8Array(await res.arrayBuffer())
      // 有的 CDN 会根据 .gz 自动设置 Content-Encoding，浏览器已经解压。
      const data = bytes[0] === 0x1f && bytes[1] === 0x8b
        ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
        : bytes.buffer
      if (valid(data)) return data
      throw new Error('文件头不对')
    } catch (err) {
      console.warn('压缩模型不可用，回退原文件', url, err)
    }
  }
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${url} HTTP ${res.status}`)
  const data = await res.arrayBuffer()
  if (!valid(data)) throw new Error(`${url} 文件头不对`)
  return data
}
