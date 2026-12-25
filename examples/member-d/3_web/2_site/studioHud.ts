// 摄影棚的屏幕文字：左上角名字、右上角返回按钮、互动按钮（成员D 是墨镜和表情，导演羊是摸一摸）、底部操作提示，以及模型没到齐时的等待提示。
import type { Act, Sitter } from '../hall/sitters'
import { $, $$, magnetize } from '../modules/util'

/** 每位主角的名字、能点的按钮和提示语 */
const CAST: Record<Sitter['kind'], { name: string; acts: Act[]; tip: string }> = {
  member: { name: '成员D', acts: ['shades', 'mood'], tip: '点墨镜、点脸试试' },
  lamb: { name: '导演羊', acts: ['pet'], tip: '点它摸一摸' },
}

export class StudioHud {
  onClose: (() => void) | null = null
  onAct: ((what: Act) => void) | null = null
  private root = $('.studio-ui')
  private closeBtn = $('.studio-close', this.root)
  private name = $('.studio-name', this.root)
  private hint = $('.studio-hint', this.root)
  private note = $('.studio-note', this.root)
  private acts = $('.studio-acts', this.root)
  private buttons = $$<HTMLButtonElement>('[data-act]', this.acts)

  constructor() {
    this.closeBtn.addEventListener('click', () => this.onClose?.())
    magnetize(this.closeBtn, 0.3, 6)
    for (const button of this.buttons) button.addEventListener('click', () => this.onAct?.(button.dataset.act as Act))
  }

  private button(act: Act) {
    return this.buttons.find((b) => b.dataset.act === act)!
  }

  /** 成员D 的按钮上写着现在的样子 */
  sync({ shades, mood }: { shades: boolean; mood: string }) {
    const button = this.button('shades')
    button.setAttribute('aria-pressed', String(shades))
    button.classList.toggle('is-on', shades)
    $('b', button).textContent = shades ? '戴着' : '头顶'
    $('b', this.button('mood')).textContent = mood
  }

  /** 和环形展厅一样收起影厅的文字和控件，所以 is-rotunda 也一起加上 */
  show(kind: Sitter['kind']) {
    const { name, acts, tip } = CAST[kind]
    this.root.setAttribute('aria-label', `${name} 特写展示`)
    this.name.textContent = name
    for (const el of $$('.studio-try', this.hint)) el.textContent = tip
    for (const button of this.buttons) button.hidden = !acts.includes(button.dataset.act as Act)
    this.root.hidden = false
    document.body.classList.add('is-rotunda', 'is-studio')
  }

  hide() {
    this.root.hidden = true
    document.body.classList.remove('is-rotunda', 'is-studio')
  }

  update(state: 'waiting' | 'ready' | 'failed') {
    this.note.hidden = state === 'ready'
    this.hint.hidden = this.acts.hidden = state !== 'ready'
    this.note.textContent = state === 'failed' ? '模型没加载出来，请返回影厅再试一次' : '正在布光'
    this.root.classList.toggle('is-waiting', state === 'waiting')
  }
}
