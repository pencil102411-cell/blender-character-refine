// 长发物理（CPU，Verlet）：约 190 根引导发，每根 14 节，在“跟着人转”的坐标系里算，人转动时给头发加反方向的惯性。
// 静止时就是原发型，不加重力（原发型已经是垂下来的样子，再加重力会塌）。几万根头发按绑定的 3 根引导发跟着走（viewer.js 的 sway）。
// 坐标 x 右、y 上、z 朝前。甩多猛、停多久都不会算坏，自测见 sim-test.mjs。
const NEIGHBORS = 6
/** 惯性留几成，1 是完全甩开 */
const INERTIA = 0.8

export class HairSim {
  /** 现在离原发型最远的一节有多远（模型单位） */
  reach = 0
  awake = false
  lastStep = 0
  rooted = []
  loose = []
  /** 半空起头的发束：根跟着旁边哪几节走、各占多少 */
  hosts = new Map()

  /**
   * model：原发型，n×k×3；前 longN 根是长发，后面是刘海。neck：脖子根的位置，头发绕它的竖轴甩。
   * unit：模型里多长算一份（1.33 米）。里面都换算成这个尺度算，弹性、阈值这些数换了模型也不用重调
   */
  constructor(model, n, k, longN, neck, unit) {
    const rest = this.rest = model.map((v) => v / unit)
    this.unit = unit
    this.ax = neck[0] / unit
    this.az = neck[2] / unit
    /** 根部低于这个高度的长发不是从头皮长出来的，是从半空接出来的 */
    this.looseY = neck[1] / unit + 0.06
    this.n = n
    this.k = k
    this.now = rest.slice()
    this.before = rest.slice()
    /** 每节的位移，n×k×4，直接当浮点贴图用 */
    this.shift = new Float32Array(n * k * 4)
    this.delta = new Float32Array(n * k * 3)
    // 每节的长度、回弹强度、最大偏移、原发型离竖轴的距离
    this.length = new Float32Array(n * k)
    this.spring = new Float32Array(n * k)
    this.limit = new Float32Array(n * k)
    this.radius = new Float32Array(n * k)
    this.near = new Int32Array(n * NEIGHBORS)
    this.rootShift = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      let total = 0
      for (let j = 1; j < k; j++) {
        const a = (i * k + j) * 3
        total += this.length[i * k + j] = Math.hypot(rest[a] - rest[a - 3], rest[a + 1] - rest[a - 2], rest[a + 2] - rest[a - 1])
      }
      let along = 0
      for (let j = 0; j < k; j++) {
        const c = i * k + j
        along += this.length[c]
        const u = total > 0 ? Math.min(1, along / total) : 0
        // 越靠近发根越硬，短发比长发硬
        const hz = 7 * (1 - u) ** 1.5 + 1.15 + 0.9 * (1 - Math.min(1, total / 0.3))
        this.spring[c] = (hz * 2 * Math.PI) ** 2
        this.limit[c] = 0.62 * along * Math.min(1, u * 1.6)
        this.radius[c] = Math.hypot(rest[c * 3] - this.ax, rest[c * 3 + 2] - this.az)
      }
    }
    // 相邻的引导发互相带着走（头发之间有摩擦），分缝两边不会各走各的裂开。刘海和长发分开算
    const samples = [2, 5, 8, 11, 13].filter((j) => j < k)
    const apart = (a, b) => {
      let sum = 0
      for (const j of samples) for (let c = 0; c < 3; c++) sum += (rest[(a * k + j) * 3 + c] - rest[(b * k + j) * 3 + c]) ** 2
      return sum
    }
    for (let i = 0; i < n; i++) {
      const found = []
      for (let m = i < longN ? 0 : longN, end = i < longN ? longN : n; m < end; m++) if (m !== i) found.push([apart(i, m), m])
      found.sort((a, b) => a[0] - b[0])
      for (let c = 0; c < NEIGHBORS; c++) this.near[i * NEIGHBORS + c] = found.length ? found[Math.min(c, found.length - 1)][1] : i
    }
    // 半空起头的发束跟着旁边从头皮长下来的头发走，根不能钉死在原地，否则一甩就和大部队分家
    for (let i = 0; i < n; i++) (i < longN && rest[i * k * 3 + 1] < this.looseY ? this.loose : this.rooted).push(i)
    for (const i of this.loose) {
      const r = i * k * 3
      const found = []
      for (const m of this.rooted) {
        if (m >= longN) continue
        let best = Infinity, node = 0
        for (let j = 1; j < k; j++) {
          const t = (m * k + j) * 3
          const d = (rest[t] - rest[r]) ** 2 + (rest[t + 1] - rest[r + 1]) ** 2 + (rest[t + 2] - rest[r + 2]) ** 2
          if (d < best) {
            best = d
            node = t
          }
        }
        found.push([best, node])
      }
      found.sort((a, b) => a[0] - b[0])
      const picked = found.slice(0, 4).map(([d, node]) => [node, 1 / (d + 1e-5)])
      const sum = picked.reduce((s, [, w]) => s + w, 0)
      this.hosts.set(i, picked.map(([node, w]) => [node, w / sum]))
    }
  }

  reset() {
    this.now.set(this.rest)
    this.before.set(this.rest)
    this.shift.fill(0)
    this.rootShift.fill(0)
    this.awake = false
    this.lastStep = this.reach = 0
  }

  /** turn：这一帧人转过的弧度。返回 shift 变没变（没变就不用传给显卡） */
  step(dt, turn) {
    if (!(dt > 0)) return false
    if (!Number.isFinite(turn)) turn = 0
    const moving = Math.abs(turn) > 1e-5
    if (moving) this.awake = true
    if (!this.awake) return false
    dt = Math.min(dt, 0.05)
    const steps = Math.max(1, Math.ceil(dt * 90 - 1e-6))
    const part = Math.max(-0.5, Math.min(0.5, turn)) / steps
    let energy = 0
    for (let s = 0; s < steps; s++) energy = this.substep(dt / steps, part)
    // 万一算坏了就回到原发型
    if (!Number.isFinite(energy) || (energy < 2.5e-9 && !moving && this.settled())) {
      this.reset()
      return true
    }
    this.smooth()
    return true
  }

  settled() {
    const { now, rest } = this
    for (let i = 0; i < now.length; i++) if (Math.abs(now[i] - rest[i]) > 4e-5) return false
    return true
  }

  smooth() {
    const { n, k, now, rest, delta, near, shift } = this
    for (let i = 0; i < now.length; i++) delta[i] = now[i] - rest[i]
    let far = 0
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < k; j++) {
        const o = (i * k + j) * 3
        for (let c = 0; c < 3; c++) {
          let sum = 0
          for (let m = 0; m < NEIGHBORS; m++) sum += delta[(near[i * NEIGHBORS + m] * k + j) * 3 + c]
          shift[(i * k + j) * 4 + c] = (delta[o + c] * 0.4 + sum * (0.6 / NEIGHBORS)) * this.unit
        }
        far = Math.max(far, delta[o] ** 2 + delta[o + 1] ** 2 + delta[o + 2] ** 2)
      }
    }
    this.reach = Math.sqrt(far) * this.unit
  }

  substep(h, turn) {
    const { now, before, rest, k, rootShift } = this
    // 小步长会变，上一步的位移按比例换算成这一步的
    const pace = this.lastStep ? h / this.lastStep : 1
    this.lastStep = h
    this.move(this.rooted, h, turn, pace)
    for (const i of this.loose) {
      const r = i * k * 3
      for (let c = 0; c < 3; c++) {
        let v = 0
        for (const [node, w] of this.hosts.get(i)) v += w * (now[node + c] - rest[node + c])
        rootShift[i * 3 + c] = v
        before[r + c] = now[r + c]
        now[r + c] = rest[r + c] + v
      }
    }
    this.move(this.loose, h, turn, pace)
    let energy = 0
    for (let i = 0; i < now.length; i += 3) {
      const d = (now[i] - before[i]) ** 2 + (now[i + 1] - before[i + 1]) ** 2 + (now[i + 2] - before[i + 2]) ** 2
      if (d !== d) return NaN
      if (d > energy) energy = d
    }
    return energy
  }

  move(list, h, turn, pace) {
    const { k, now: p, before: q, rest, length, spring, limit, radius, rootShift } = this
    const cos = Math.cos(-turn), sin = Math.sin(-turn)
    for (const i of list) {
      const ox = rootShift[i * 3], oy = rootShift[i * 3 + 1], oz = rootShift[i * 3 + 2]
      for (let j = 1; j < k; j++) {
        const c = i * k + j, t = c * 3
        const w = spring[c], damping = 0.6 * Math.sqrt(w) + 0.5
        const soft = 1 / (1 + damping * h + w * h * h), pull = w * h * h
        // 人转过去，相对人来说头发反着转（位置和上一步一起转，速度方向也跟着转）
        const x = p[t] - this.ax, z = p[t + 2] - this.az
        const x0 = p[t] + (cos * x + sin * z - x) * INERTIA, y0 = p[t + 1], z0 = p[t + 2] + (cos * z - sin * x - z) * INERTIA
        const vx = (p[t] - q[t]) * pace, vy = (p[t + 1] - q[t + 1]) * pace, vz = (p[t + 2] - q[t + 2]) * pace
        q[t] = x0
        q[t + 1] = y0
        q[t + 2] = z0
        p[t] = x0 + (cos * vx + sin * vz - pull * (x0 - rest[t] - ox)) * soft
        p[t + 1] = y0 + (vy - pull * (y0 - rest[t + 1] - oy)) * soft
        p[t + 2] = z0 + (cos * vz - sin * vx - pull * (z0 - rest[t + 2] - oz)) * soft
      }
    }
    for (let pass = 0; pass < 2; pass++) {
      for (const i of list) {
        const ox = rootShift[i * 3], oy = rootShift[i * 3 + 1], oz = rootShift[i * 3 + 2]
        for (let j = 1; j < k; j++) {
          const c = i * k + j, t = c * 3, b = t - 3
          const rx = rest[t] + ox, ry = rest[t + 1] + oy, rz = rest[t + 2] + oz
          // 1. 离原位别太远，越远越拉不动
          let x = p[t] - rx, y = p[t + 1] - ry, z = p[t + 2] - rz
          const far = Math.hypot(x, y, z)
          const keep = far > 1e-9 ? limit[c] * Math.tanh(far / limit[c]) / far : 1
          x = rx + x * keep
          y = ry + y * keep
          z = rz + z * keep
          // 2. 不往身体里钻
          const inner = radius[c] * 0.95
          let ax = x - this.ax, az = z - this.az, r = Math.hypot(ax, az)
          if (r < inner && r > 1e-6) {
            x = this.ax + ax * inner / r
            z = this.az + az * inner / r
          }
          // 3. 每节长度不变
          const dx = x - p[b], dy = y - p[b + 1], dz = z - p[b + 2]
          const s = length[c] / (Math.hypot(dx, dy, dz) || 1)
          x = p[b] + dx * s
          y = p[b + 1] + dy * s
          z = p[b + 2] + dz * s
          if (pass) {
            ax = x - this.ax
            az = z - this.az
            r = Math.hypot(ax, az)
            if (r < inner && r > 1e-6) {
              x = this.ax + ax * inner / r
              z = this.az + az * inner / r
            }
          }
          p[t] = x
          p[t + 1] = y
          p[t + 2] = z
        }
      }
    }
  }
}
