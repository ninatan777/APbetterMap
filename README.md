<p align="center">
  <img src="docs/banner.png" width="960" alt="蓝原更好的地图 APbetterMap">
</p>

<p align="center">
  <a href="https://www.bilibili.com/video/BV1r21zzVEMr/"><img src="https://img.shields.io/badge/B站视频-14.2万播放-FB7299?logo=bilibili&logoColor=white" alt="Bilibili 14.2万播放"></a>
  <a href="https://github.com/KaCarl19/APbetterMap/releases"><img src="https://img.shields.io/github/v/release/KaCarl19/APbetterMap" alt="GitHub Release"></a>
  <a href="https://github.com/KaCarl19/APbetterMap/releases"><img src="https://img.shields.io/github/downloads/KaCarl19/APbetterMap/total?label=下载" alt="下载量"></a>
  <a href="https://github.com/KaCarl19/APbetterMap/stargazers"><img src="https://img.shields.io/github/stars/KaCarl19/APbetterMap?style=flat" alt="Stars"></a>
  <img src="https://img.shields.io/badge/平台-Windows-2677B8" alt="Windows">
</p>

<p align="center">
  <b>中文</b> · <a href="#english">English</a>
</p>

# 蓝原更好的地图 APbetterMap

《蓝色星原：旅谣》PC 版的**免费开源**外置实时大地图。它只**截屏读取**游戏左上角的小地图，在独立窗口里实时显示你在大地图上的位置、朝向、轨迹和互动地图点位，跑图再也不用反复打开大地图。

> 🎬 介绍视频：[【蓝色星原：旅谣】免费开源的实时地图工具，跑图再也不用开大地图](https://www.bilibili.com/video/BV1r21zzVEMr/)
> 💬 反馈 QQ 群：697437136

## 📊 玩家反响

视频 2026-12-02 发布后，一周内收到了很多玩家的支持（数据截至 2026-12-08，北京时间）：

| B 站播放 | 点赞 | 投币 | 收藏 | 转发 | GitHub 下载 | GitHub Star |
| --- | --- | --- | --- | --- | --- | --- |
| **14.2 万** | 2856 | 1732 | **6105** | 2171 | **1.9 万+** | 121 |

评论区的建议大多已经做进了软件：地图区域边界、日服 / 台服 / 云游戏识别、扫图涂色和可调半径、画线跟跑路线、标记完成快捷键、自动标记完成、只显示星辉矿等搜索结果、手机同步扫图范围、悬浮小地图、路线分享码、手动选择小地图位置……感谢每一条反馈！

## 🛡️ 安全说明

- **只读截屏**：像录屏软件一样截取画面。不注入游戏、不装驱动、不读写内存、不改游戏文件、不抓包。
- **不模拟键鼠**：不自动跑图、不自动打怪，所有操作都由你自己完成。
- **不抢焦点**：运行时不弹窗，启动时焦点会还给游戏。
- **源码公开**：任何人都可以检查。联网只用于检查 GitHub 新版本和下载地图素材；手机同步只在你自己的局域网内。
- 这是非官方工具，官方规则以游戏公告为准。

## ✨ 功能

| 功能 | 说明 |
| --- | --- |
| 🧭 实时定位 | 带朝向的玩家箭头和轨迹；拖动暂停跟随，按 `F` 回到当前位置。支持新芽山谷、弗利斯城邦、夏露露村，自动识别区域。 |
| 🎯 自动 / 手动校准 | 自动适配各种分辨率、宽高比（含带鱼屏）、窗口模式和界面缩放；识别不准时可**手动框选小地图位置**，云游戏和任何窗口都能用。 |
| 🗂️ 点位图层 | 宝箱、传送、星律、乌咪、奇波解谜、首领、奇波蛋等按类别开关，并显示当前区域完成数量。 |
| 🔍 搜索与附近 | `Ctrl+F` 搜索名称或分类，可只在地图上显示搜索结果（如只看星辉矿）；附近列表按距离显示未完成点位。 |
| ✅ 完成记录 | 双击、右键或快捷键 `Ctrl+Alt+D` 标记完成，`Ctrl+Z` 撤销，按 `H` 隐藏已完成。 |
| ✨ 自动标记完成 | 识别星识经验、快捷阅读或星律拾取提示，或检测到小地图内对应点位已完成（无图标，或探索挑战右下角出现绿色对勾）时，自动勾选已完成的宝箱、解谜、挑战、乌咪、星律及阅读物。 |
| 🧭 刷奇波扫图 | 黄色覆盖显示今天扫过的范围，自动识别步行 / 骑乘切换半径（可调 5–200 米），每天北京时间 04:00 清空；可自定义提示音。 |
| 🛣️ 路线 | 内置预设路线；画线跟跑（带方向箭头）；保存自己的路线并在列表里随时显示；用 `APBR1:` 分享码或文件分享。 |
| 📍 自定义标记 | 地图空白处右键添加；可用 `APBM1:` 分享码或 `.apbmarks.json` 文件分享、导入导出。 |
| 🗗 悬浮小地图 | 置顶、鼠标穿透、不抢焦点，单屏玩家可叠在游戏上；可选「对截屏隐身」。默认 `Ctrl+Alt+M` 显示 / 隐藏。 |
| 📱 手机同步 | 同一 Wi-Fi 下扫码打开手机网页地图，实时显示位置和扫图范围，完成状态双向同步。 |
| 💾 进度备份 | 导出 / 合并导入进度，存档自动备份，损坏时自动恢复；新版会自动发现旧版进度。 |
| 🙋 新手提示 | 首次打开会逐个介绍各功能的位置，可随时跳过，也能从公告卡片重新打开。 |

<p align="center">
  <img src="docs/demo.gif" width="800" alt="在地图侧栏搜索宝箱并跳转到结果">
</p>

<p align="center">
  <img src="docs/screenshot-main.png" width="960" alt="弗利斯城邦地图与图层侧栏">
</p>

<details>
<summary>更多界面截图</summary>

| 搜索点位 | 附近点位 | 自定义标记 |
| --- | --- | --- |
| ![搜索宝箱](docs/screenshot-search.png) | ![附近未完成点位](docs/screenshot-nearby.png) | ![自定义标记](docs/screenshot-marker.png) |

</details>

## 🚀 快速开始

1. 到 [Releases](https://github.com/KaCarl19/APbetterMap/releases) 下载 `APbetterMap-*-win64-setup.exe`（安装版）或 `APbetterMap-*-win64-full.zip`（免安装，解压到可写文件夹，不要放在 `C:\Program Files`）。都已附带地图素材，无需安装 Python。
2. 运行 `APbetterMap.exe`。首次运行会生成约 250 MB 地图缓存（十几秒）。
3. 游戏用**窗口或无边框全屏**，保持左上角小地图可见，几秒内即可定位。

- 更新：覆盖到原文件夹即可保留进度；装到新文件夹时会自动发现旧版进度并提示导入。
- 卸载：设置、缓存、记录和日志都在 exe 所在文件夹里，删除该文件夹即可。
- exe 未签名，Windows 可能提示「未知发布者」。请确认文件来自本项目的 GitHub Releases 后再运行。

## ❓ 常见问题

| 问题 | 处理方法 |
| --- | --- |
| 一直「未找到游戏」 | 5 秒后点状态栏的「手动选择游戏窗口」。TapTap、日服、台服等版本一般都能自动识别。 |
| 云游戏 / 其他窗口 | 把游戏画面留在前台且无遮挡，点「手动选择游戏窗口」→「显示其他窗口」；小地图位置不对时用「手动选择小地图」框一下。 |
| 小地图不可见 | 关闭挡住左上角的菜单或窗口。右上角绿灯 = 已定位，黄灯 = 搜索中，灰灯 = 看不到小地图。 |
| 截屏黑屏 | 独占全屏无法截屏，请改为窗口或无边框全屏。 |
| 定位慢 / 偶尔跳 | 启动或传送后通常 0.5–2 秒定位，相似地形会自行纠正。室内、副本没有底图。 |
| 会联网吗？ | 启动约 8 秒后访问一次 GitHub 检查新版本，不上传任何信息；只有点「下载素材」时才下载地图素材。 |

点位可能包含尚未开放的内容。距离按「游戏 1 单位 = 1 米」换算。

## 🛠 从源码运行

需要 Windows 和 Python 3.12+：

```powershell
pip install numpy opencv-python mss pillow
```

地图素材请从 Releases 下载 `APbetterMap-assets-*.zip`，解压到项目根目录（得到 `maps/tiles/` 和 `maps/poi/`）。**请优先使用素材包**，避免给原站增加负载；素材包失效时再用 `tools/fetch_tiles.py` / `tools/fetch_poi.py`。

```powershell
pythonw app.py                                 # 启动
python -m unittest discover -s tests           # 测试（部分需要本地截图样本）
python app.py --selftest <截图目录>             # 离线回放小地图截图
```

用户数据保存在 `data/user.json`，窗口与校准设置在 `config.json`，日志在 `logs/bsm.log`（北京时间），都只存在本机。

## 🙏 鸣谢

- 预设路线：新芽山谷、弗利斯的完整扫图、极简扫图、Boss 路线和幻蝶×影蝠定向路线来自 B 站 UP 主「故障杭州人」的视频 <https://www.bilibili.com/video/BV1Db1rzeEpw/>，由视频画面提取，个别位置可能有少量偏差。
- 游戏图标：素素地图 lsxy.susudesu.com（CC BY-NC 4.0；游戏图片版权归上海蛮啾）。
- 以及 B 站评论区和 QQ 群里每一位提建议、报问题的玩家。

<a name="素材来源与免责声明"></a>

## ⚠️ 素材来源与免责声明

本项目是玩家个人制作的非官方工具，**与《蓝色星原：旅谣》的开发商、发行商及下列素材站点均无任何关联**，也未获得其授权或认可。

| 素材 | 来源 | 获取方式 |
| --- | --- | --- |
| 新芽山谷、弗利斯城邦底图瓦片 | B站 Wiki「蓝色星原：旅谣 WIKI」社区地图（wiki.biligame.com/ap；与星原档案室互动地图所用底图相同） | Releases 素材包附带；备用：`tools/fetch_tiles.py` |
| 夏露露村底图 | 星原档案室 互动地图（promilia.wiki） | Releases 素材包附带；备用：`tools/fetch_poi.py` |
| 互动地图点位数据、点位图标 | 星原档案室 互动地图（promilia.wiki） | Releases 素材包附带；备用：`tools/fetch_poi.py` |
| 区域轮廓与名称 | [星原档案室区域探索数据](https://promilia.wiki/interactive-map/js/region-exploration-data.js) | Releases 素材包附带；也可在工具内下载素材 |
| 地图上的游戏图标 | 素素地图 lsxy.susudesu.com（CC BY-NC 4.0；游戏图片版权归上海蛮啾） | Releases 素材包附带 |
| 游戏画面、地图美术、图标原画 | 《蓝色星原：旅谣》（积咪网络开发、蛮啾网络发行） | 由上述站点整理，本项目不直接提取游戏文件 |

- Git 仓库不提供上述素材的数据包。为避免每位用户都去原站重复抓取，**Releases 发布包附带了一份素材副本**并保留来源说明（包内 `素材来源与免责声明.txt`）。附带素材仅供个人非商业使用，请勿二次分发或用于商业用途。
- 点位数据由社区从游戏配置中整理，**不保证准确、完整或与当前版本一致**。
- 本工具仅供学习交流和个人游戏辅助，禁止商业用途。使用产生的任何后果（包括但不限于账号风险）由使用者自行承担。
- 权利人如认为有不妥（包括发布包中附带的素材），请通过 [GitHub Issue](https://github.com/KaCarl19/APbetterMap/issues) 联系，我们会及时删除或调整。

本项目自身的代码（不含上述第三方素材）仅供个人学习参考。

---

<a name="english"></a>

# APbetterMap (English)

<p align="center"><a href="#蓝原更好的地图-apbettermap">中文</a> · <b>English</b></p>

A **free and open-source** real-time external map for the PC version of *Azur Promilia* (《蓝色星原：旅谣》). It **only reads screen captures** of the in-game minimap (top-left corner) and shows your position, facing, trail and interactive map markers on the full map in a separate window — no more opening the in-game map every few seconds.

> 🎬 Intro video (Chinese): [Bilibili BV1r21zzVEMr](https://www.bilibili.com/video/BV1r21zzVEMr/)
> 💬 Feedback: QQ group 697437136 or [GitHub Issues](https://github.com/KaCarl19/APbetterMap/issues)
>
> The app's interface is in Chinese.

## 📊 Community response

Within a week of the video's release on 2026-12-02 (figures as of 2026-12-08, Beijing time):

| Bilibili views | Likes | Coins | Favorites | Shares | GitHub downloads | GitHub stars |
| --- | --- | --- | --- | --- | --- | --- |
| **142K** | 2,856 | 1,732 | **6,105** | 2,171 | **19K+** | 121 |

Most suggestions from the comment section have since shipped: region borders, JP/TW/cloud client support, sweep coverage with adjustable radius, route drawing, completion hotkey, auto-completion, search-result-only display, phone sync, floating minimap, route share codes, manual minimap selection, and more. Thank you!

## 🛡️ Safety

- **Screen capture only** — like a screen recorder. No injection, no drivers, no memory reading/writing, no game file changes, no packet capture.
- **No input simulation** — no auto-pathing or auto-combat; you play the game yourself.
- **No focus stealing** — no pop-ups; focus returns to the game on launch.
- **Open source** — network access is only used to check GitHub for updates and download map assets; phone sync stays on your local network.
- This is an unofficial tool; the game's official rules take precedence.

## ✨ Features

| Feature | Description |
| --- | --- |
| 🧭 Live tracking | Player arrow with facing and trail; drag to pause follow, `F` to recenter. Supports 新芽山谷, 弗利斯城邦 and 夏露露村 with automatic region detection. |
| 🎯 Auto / manual calibration | Handles any resolution, aspect ratio (incl. ultrawide), window mode and UI scale; you can also **select the minimap area manually**, which works for cloud gaming and any window. |
| 🗂️ Marker layers | Chests, teleports, 星律, 乌咪, puzzles, bosses, eggs and more, toggled per category with per-region completion counts. |
| 🔍 Search & nearby | `Ctrl+F` search with an option to show only the results on the map; nearby list of unfinished markers sorted by distance. |
| ✅ Completion | Double-click, right-click or `Ctrl+Alt+D` to mark done, `Ctrl+Z` to undo, `H` to hide completed. |
| ✨ Auto-completion | Detects in-game pickup/reading prompts or confirmed minimap completion (missing icon, or a bottom-right green checkmark on completed challenges) to check off completed chests, puzzles, challenges, 乌咪, 星律 and readings. |
| 🧭 Daily sweep | Yellow coverage of where you have been today; radius switches automatically between walking and riding (adjustable 5–200 m) and resets at 04:00 Beijing time; custom alert sound. |
| 🛣️ Routes | Built-in preset routes, freehand route drawing with arrows, saved routes in a list, sharing via `APBR1:` codes or files. |
| 📍 Custom markers | Right-click to add; share via `APBM1:` codes or `.apbmarks.json` files. |
| 🗗 Floating minimap | Always-on-top, click-through overlay for single-monitor players, optionally hidden from screen capture. `Ctrl+Alt+M` by default. |
| 📱 Phone sync | Scan a QR code on the same Wi-Fi to open a mobile web map showing your position and sweep coverage, with two-way completion sync. |
| 💾 Backup | Export / merge-import progress, automatic backups and recovery; new versions find old progress automatically. |
| 🙋 Guided tour | A first-run walkthrough of where everything is; skippable and replayable. |

## 🚀 Quick start

1. Download `APbetterMap-*-win64-setup.exe` (installer) or `APbetterMap-*-win64-full.zip` (portable; extract to a writable folder, not `C:\Program Files`) from [Releases](https://github.com/KaCarl19/APbetterMap/releases). Map assets are included; no Python needed.
2. Run `APbetterMap.exe`. The first launch builds a ~250 MB map cache (about ten seconds).
3. Play in **windowed or borderless fullscreen** with the minimap visible; tracking starts within seconds.

The exe is unsigned, so Windows may warn about an unknown publisher — only run files downloaded from this project's GitHub Releases. All settings, cache and progress live next to the exe; delete the folder to uninstall.

## 🛠 Run from source

Windows + Python 3.12+:

```powershell
pip install numpy opencv-python mss pillow
pythonw app.py
```

Extract `APbetterMap-assets-*.zip` from Releases into the project root first (`maps/tiles/`, `maps/poi/`). Please prefer the asset pack over re-fetching from the source sites.

## 🙏 Credits & disclaimer

- Preset routes: extracted from the videos of Bilibili creator 「故障杭州人」 (<https://www.bilibili.com/video/BV1Db1rzeEpw/>); positions may be slightly off.
- Game icons: 素素地图 lsxy.susudesu.com (CC BY-NC 4.0; game artwork © 上海蛮啾).
- Map tiles: Bilibili Wiki community map (wiki.biligame.com/ap) and 星原档案室 (promilia.wiki); marker data and region outlines: 星原档案室. Game art © the game's developer (积咪网络) and publisher (蛮啾网络).

This is an unofficial fan-made tool with **no affiliation with or endorsement by** the game's developer, publisher or the asset sites above. Bundled assets are for personal, non-commercial use only. Marker data may be incomplete or outdated. Use at your own risk. Rights holders may request removal via [GitHub Issues](https://github.com/KaCarl19/APbetterMap/issues). See the Chinese section [素材来源与免责声明](#素材来源与免责声明) for the full table.
