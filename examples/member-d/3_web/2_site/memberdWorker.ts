// 后台线程：下载并解码成员D 的模型，特写版要解 0.1–0.5 秒，放在主线程会卡一下。
import { buffersOf, decodeMember, type MemberData } from './memberdData'

export type MemberMessage = { data: MemberData } | { error: string } | { done: true }

/** 影厅版的地址、特写版的地址（不要就是 null）、影厅版本身要不要交出来 */
export type MemberRequest = [base: string, full: string | null, wantBase: boolean]

const port = self as unknown as Worker
port.onmessage = async ({ data: request }: MessageEvent<MemberRequest>) => {
  try {
    for await (const data of decodeMember(...request)) port.postMessage({ data } satisfies MemberMessage, buffersOf(data))
    port.postMessage({ done: true } satisfies MemberMessage)
  } catch (err) {
    port.postMessage({ error: String(err) } satisfies MemberMessage)
  }
}
