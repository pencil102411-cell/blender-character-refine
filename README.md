# blender-character-refine

**Blender 人物模型精修和上网页**：把 AI 生成的（Tripo、混元、Meshy、Rodin 等）或扫描来的人物模型，修到和参考图并排看像同一个人，再放上网页做 360° 特写展示：几万根真实发丝，拖动时头发会飘。

![脸部流程效果：原图、原始模型、脚本跑完](assets/脸部流程效果.jpg)

*从左到右：参考图、AI 生成的原始模型、只跑脸部脚本的结果（没有手工修补），以及左右两个角度。*

采用 [Agent Skills](https://agentskills.io) 开放格式：Claude Code、Codex 等支持该格式的 agent 可以直接安装。

## 能做什么

| 任务 | 交付 |
| --- | --- |
| 脸不像、脸吓人、下巴不对 | 原图对位、照片贴脸、下颌按原图轮廓自动贴合、校肤色，用像素误差说话 |
| 头发像塑料、像硬块 | 从雕刻面读毛流，重新长出真实发丝和皮草 |
| 耳环没挂上、领口对不上 | 耳朵、耳环、眼镜、脖子、领口重做，处理接缝 |
| 放上网页 | 减面烘贴图、抽毛、烘遮光和影子、压缩打包，得到一个能拖着转、头发会飘的页面 |
| 接进已有的 3D 网站 | 眨眼、视线、表情、小互动、手机适配的做法和参考代码 |
| 验收 | 数字标准、看图清单、线上线下逐个文件比对 |

不做：从零雕刻、硬表面道具、绑骨和动作动画、图生 3D 本身。

## 哪些能直接用，哪些要照着改

- **通用脚本**：脸部流程（`scripts/`）和上网页的导出、打包、检查、比对（`scripts/web/`），改配置就能用。
- **参考代码**：毛流追踪、皮草、耳朵、领口、眨眼、表情、小互动，在 `examples/member-d/`。坐标写死在参考角色上，换角色要照着改。
- 目前只在一个角色上完整走通过，另用一个故意刁难的小工程测过上网页脚本。没在真手机和弱显卡上测过。

## 目录

| 文件 | 内容 |
| --- | --- |
| `SKILL.md` | 用户要求、精修过程、完成标准、放上网页、脚本表 |
| `references/01`–`06` | 要求与验收、脸、耳朵配件脖子与接缝、头发与皮草、完成标准与审核、踩坑表 |
| `references/07`–`10` | 上网站流程、网页数据打包、网页端实现、上网站验收与踩坑 |
| `scripts/` | 精修脚本；`scripts/web/` 是上网页脚本 |
| `assets/` | 配置范例；`assets/web-viewer/` 是能直接跑的网页模板 |
| `examples/member-d/` | 参考角色的原始脚本和网页代码 |

## 需要什么

- Blender 5.2 以上（在 5.3 上跑通）
- Python 3.10 以上，装有 numpy、scipy、Pillow
- 上网页另需 playwright、Node 和 three.js（在 0.187 上跑通）。three.js 要自己放，做法见 `references/08`
- 显存建议 8 GB，内存 16 GB 时同一时间只开一个 Blender

## 安装

仓库根目录就是技能目录。克隆到所用 agent 的技能目录，文件夹名保持 `blender-character-refine`。

| Agent | 技能目录 |
| --- | --- |
| Claude Code | `~/.claude/skills/`（只给当前项目用：项目内 `.claude/skills/`） |
| Codex | `$CODEX_HOME/skills/`，默认 `~/.codex/skills/` |
| 其他支持 Agent Skills 的工具 | 各工具的 skills 目录，以其文档为准 |

Windows PowerShell（以 Claude Code 为例；Codex 把 `.claude` 换成 `.codex`）：

```powershell
git clone https://github.com/pencil102411-cell/blender-character-refine.git "$HOME\.claude\skills\blender-character-refine"
```

macOS / Linux：

```bash
git clone https://github.com/pencil102411-cell/blender-character-refine.git ~/.claude/skills/blender-character-refine
```

安装后新开一个会话生效。以后更新：进入该目录执行 `git pull`。

## 使用示例

直接描述需求即可自动触发。也可以显式调用：Claude Code 输入 `/blender-character-refine`，Codex 输入 `$blender-character-refine`。

```text
这个角色是图生 3D 出来的，脸跟原图不像，下巴也短了一点，帮我修到跟图片一样。
```

```text
头发像一整块塑料，换成真实的发丝，皮草也一起做。
```

```text
把修好的这个人物放到我的网站里，加特写展示，可以 360 度查看，拖动时头发会飘。
```
