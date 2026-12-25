# 放上网页：参考项目原始代码

同一个角色从 .blend 到网站的真实脚本和网页代码。坐标写死、依赖原网站的其他文件，**不能直接运行**，用来查某个做法的细节。通用的部分先用 `scripts/web/` 和 `assets/web-viewer/`。

**坐标**：网页里 x 右、y 上、z 朝前，等于模型的 (Y, Z, X)。1 单位 = 1.33 米，原点在胸口，鞋底 y = −0.4906，头发绕的竖轴在 z = −0.128。

## 1_data：.blend → 模型文件

| 文件 | 做什么 |
|---|---|
| dump1、maps | 从 .blend 导出头，按叠放顺序烘五块皮的颜色 |
| eyegeo | 切眼缝、眼皮厚度、独立眼球、虹膜贴图 |
| dec、dec_b | 减面（Blender 里跑） |
| head2 | 眼周布线、眼皮转动、六个表情形变；头发下面垫一层发根色的内帽 |
| hair0、hvis | 抽头发，体素透光算遮光 |
| headfix | 嘴缝的光和法线抹顺、清碎片、耳朵提亮 |
| pack0 | 打包头；拉顺折得太急的游丝，耳环周围的头发让开 |
| guide | 选引导发、绑定 |
| body1、body2、bvis、uvb2、bakebody、bodytex、bodyvis | 身体减面、展 UV、转贴图、皮草、遮光 |
| bodyfix、backfix | 修手、指甲、表、丝袜；补外套后背 |
| packb、lod_in、lod、chair、pack1 | 打包身体、做远看的低面数版、椅子和影子、合成两个文件 |
| fithair、fith | 毛发明暗对着 .blend 渲染图自动拟合 |
| run.sh、runb.sh | 跑的顺序。先设环境变量 PYTHON、BLENDER |

## 2_site：网页（TypeScript，three.js）

| 文件 | 做什么 |
|---|---|
| memberd | 角色本体：加载、拼装、眨眼、视线、呼吸、表情、降档 |
| memberdShader | 所有着色器：毛发、皮肤、眼睛、镜片、地面、背景 |
| memberdData、memberdWorker、loadPacked | 解码，放后台线程，先要 .gz |
| memberdActs | 五个表情的数值、墨镜的曲线、点在身上哪里 |
| hairSim | 头发物理，含拨头发 |
| studio、studioHud、studio.css | 特写空间、屏幕按钮 |
| sitters | 让不同角色都能进同一个特写空间的接口 |
| dragVelocity | 拖动松手后的惯性 |
| memberStage、memberLight | 站进网站场景：站位、追光、脚下影子 |

代码里 import 的 `../app/…`、`../modules/util`、`./light` 属于原网站，没有收进来。`app/context` 里的 `Space` 就是 07 第 5 节说的全屏空间接口：拖动、缩放、点击、悬停、键盘、改窗口大小、每帧更新。

## 3_test：检查脚本

simtest（物理）、badfile（坏文件）、align（五官对位）、bald（露头皮像素）、gpu、perf、perfhall（帧时间）、site（指定角度拍图）、flick（甩头连拍）、func（真实鼠标键盘走流程）、edge（下载失败、慢网、Safari 内核、减少动态）、phone（手机）、acts（表情和墨镜）、comb（拨头发）、hall、enter（网站场景）、fix、recheck（审核问题回归）。

## 4_fur_only：全身短毛的角色

一条命令 `build_lamb.py` 走完：dump（导出）→ decimate（减面）→ pack（抽毛、梳顺、压低贴身的、留飞毛、遮光、打包）。`lamb*.ts` 是网页端。没有长发物理和换表情，会看人、眨眼，也能进同一个特写空间 360° 看、摸一摸（见 `2_site/sitters.ts`）。适合吉祥物、动物。
