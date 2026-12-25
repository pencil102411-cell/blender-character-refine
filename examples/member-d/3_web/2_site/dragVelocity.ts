/**
 * 用事件间隔估算松手速度，单位 rad/s。保留很短的近期运动，反向立即丢弃旧方向。
 * 主厅与环形展厅共享。位移本身由相机直接响应，不对它进行二次缓动。
 */
export class DragVelocity {
  mouse = true
  private last = 0
  private vx = 0
  private vy = 0
  private pendingX = 0
  private pendingY = 0

  start(t: number, mouse: boolean) {
    this.last = t
    this.mouse = mouse
    this.vx = this.vy = this.pendingX = this.pendingY = 0
  }

  move(dx: number, dy: number, t: number) {
    this.pendingX += dx
    this.pendingY += dy
    const ms = t - this.last
    if (ms < 2) return
    const a = 1 - Math.exp(-ms / 19)
    const x = this.pendingX * 1000 / ms
    const y = this.pendingY * 1000 / ms
    this.vx = (x * this.vx < 0 ? 0 : this.vx * (1 - a)) + x * a
    this.vy = (y * this.vy < 0 ? 0 : this.vy * (1 - a)) + y * a
    this.pendingX = this.pendingY = 0
    this.last = t
  }

  end(t: number, cancelled: boolean, radiansPerPixel: number) {
    // 停稳再放开时不滑行。慢速微调按屏幕像素判断，缩放后手感也一致。
    const age = Math.max(0, t - this.last)
    const fade = Math.max(0, 1 - Math.max(0, age - 12) / (this.mouse ? 36 : 54))
    const speed = Math.hypot(this.vx, this.vy) / radiansPerPixel
    const threshold = this.mouse ? 85 : 35
    const weight = cancelled ? 0 : fade * fade * Math.min(1, Math.max(0, (speed - threshold) / 210))
    return {
      x: Math.max(-9, Math.min(9, this.vx * weight)),
      y: Math.max(-6, Math.min(6, this.vy * weight)),
    }
  }
}

/** 指数阻尼的位移积分，避免不同帧率下滑行距离不同。 */
export const coastStep = (dt: number, friction: number) => -Math.expm1(-dt * friction) / friction
