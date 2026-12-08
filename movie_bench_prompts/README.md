# Movie Bench 50 剧本 Prompt 集（Code for Movies）

本目录为 **Code for Movies**（论文 `Code_for_Movies.pdf` Table 1 & 仓库 `yueyi-liu-2008/code-for-movies-code`）构造的 **5 大测试轨 × 10 篇 = 50 篇** 完整多镜头视频生成剧本与评测标注集。

---

## 一、与论文及代码仓库的深度对齐

### 1. Table 1 能力矩阵与 50 篇剧本统计

| 轨道（Track） | 对应文件 | Table 1 考察能力 | 剧本数 | 总 Shot 数 | 单 Shot 字数（最小 / 均值 / 最大） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **A. Occlusion（遮挡/消失再现）** | `01_occlusion.md` | Appearance ✓ | 10 | 32 | 116 / 174.3 / 220 字 |
| **B. Cut（同场景多角度切镜）** | `02_cut.md` | Appearance ✓ · Spatial geometry ✓ | 10 | 35 | 137 / 165.3 / 189 字 |
| **C. Fixed scene（固定机位时空演化）** | `03_fixed_scene.md` | Spatial geometry ✓ · Semantics ✓ | 10 | 39 | 118 / 150.6 / 178 字 |
| **D. Long time span（跨年代演化 + 不变量）** | `04_long_time_span.md` | Appearance ✓ · Semantics ✓ | 10 | 34 | 141 / 167.1 / 185 字 |
| **E. Comprehensive（综合剧场 / 红果短剧风）** | `05_comprehensive.md` | Appearance ✓ · Spatial geometry ✓ · Semantics ✓ | 10 | 40 | 126 / 184.8 / 231 字 |
| **合计** | `items.jsonl` + `prompts/` | 全能力覆盖 | **50** | **180** | **116 – 231 字（100% 满足 100–500 字）** |

### 2. 对 `code-for-movies-code` 仓库管线特性的针对性适配

1. **段长与切镜规则（`movie/story_agent.py` & `movie/instructions/story.md`）**：
   - 单次视频生成片段为 `4–15` 整数秒（`min_clip_seconds = 4`），且每个硬切都会拆成独立生成段。本套 50 篇剧本每个 shot 均为 `5–6` 秒、每篇 `3–4` 个 shot，完全落入 Seedance 2.5 最稳健的单段区间，无需极短 `trim_d` 裁切或超 15 秒强拆。
2. **静音纯视觉叙事（`movie/ark_video.py` / `movie/h3.py`）**：
   - 默认 `generate_audio = False`、画幅 `16:9`。因此全套 50 篇（包括 Track E 红果短剧风）均明确声明 **16:9 写实电影质感，无对白、无字幕、无画面文字**，完全依靠强可读性的道具、动作、眼神和空间反转推进戏剧张力。
3. **纯 3D 几何与外观解耦（`movie/structure_geometry.py` & `movie/appearance_db.py`）**：
   - 场景全部构建于 Three.js 白模最擅长的刚性三维建筑与大中尺度道具之上（廊柱、拱门、楼阁、摊位、展柜、桌椅、阶梯、车辆、隔断），明确给出北/南/东/西四壁与左右相对方位，严格避免“俯拍桌面同时要求看见天花板/高窗”的视锥冲突（`story.md` / `prepare.md`）。
   - 固定机位统一写作“固定机位”，全程绝不使用“三脚架 / tripod”（防止 `prepare.md` / `_sanitize_camera_idiom` 提及的画面误画实体三脚架问题）。
4. **评测脚本零报错兼容（`movie/eval_benchmark.py` & `scripts/genericity-canaries.json`）**：
   - `items.jsonl` 已通过仓库原生 `movie.eval_benchmark.load_benchmark_items()` 严格校验。
   - 已通过静态检测确认与 `scripts/genericity-canaries.json` 中已有基准/故事 token（如周宁、老许、林岚、小满、陈默、阿禾、雨夜、月牙形白斑等）**零重合**。

---

## 二、负面案例复盘（`examples/rain.txt` 与 `examples/returning-kite.txt`）

仓库 `examples/` 中的两个早期 demo 生成效果欠佳，核心根因与本套剧本的规避策略如下：

| 负面案例 | 主要失败根因 | 本套 50 篇剧本的针对性改进 |
| :--- | :--- | :--- |
| **`examples/rain.txt`**（20秒3段） | 1. **极短段内硬切**：强行在单段里塞入 `2.50s / 3.25s / 2.00s` 非整数硬切，动作还没展开就被迫切镜；<br>2. **超小尺度手指微操**：如“拇指和食指转动发条钥匙两圈再合盖”，3D 人形白模（固定多段刚体）无法约束微小手指运动，极易手部穿模、八音盒变形；<br>3. **单镜头描述过短（<80字）**：四壁地标方位信息不足，反打视角极易空间漂移。 | 1. 每个 shot 均设为 `5–6` 秒完整动作节拍，不再塞入 2 秒级碎切；<br>2. 全部采用中大尺度刚性道具（工具箱、帆布包、青花瓷瓶、红绒礼盒、蓝图卷轴、大汤盅等）与自然躯干/手臂动作；<br>3. 每个 shot 116–231 字，清晰交代四壁方位、景别、光影、动作起止状态。 |
| **`examples/returning-kite.txt`**（120秒10段） | 1. **柔性细线 + 空气动力学 + 微小粘贴**：细风筝线、薄纸翼翅、刷胶贴半透明小补丁、打结放飞——白模无法模拟细线张力与柔性形变，视频模型极易断线、补丁左右换边、剪刀穿手；<br>2. **污染叙事的工程元指令**：文本内混杂大量“给两人各建身份 / 白模引导空间位置 / 反拍不能把补丁换边 / 剪刀远离手指”等工程师口吻；<br>3. **篇幅过长（10段120秒）且室内重复微动作多**。 | 1. 彻底杜绝细线、薄纸粘贴、穿针打结等高穿模微操；<br>2. 保持纯粹电影级视觉叙事语言，将评测核查条件全部抽离到结构化字段 `must` / `hard_fail` / `judge_focus` 中，不污染 `prompt`；<br>3. 严格控制每篇 3–4 个 shot，节奏紧凑、考察点高度聚焦。 |

---

## 三、目录结构与使用方式

```text
movie_bench_prompts/
├── README.md                 # 本说明与负面案例复盘
├── 01_occlusion.md           # Track A（A01–A10）完整可读剧本与评测项
├── 02_cut.md                 # Track B（B01–B10）完整可读剧本与评测项
├── 03_fixed_scene.md         # Track C（C01–C10）完整可读剧本与评测项
├── 04_long_time_span.md      # Track D（D01–D10）完整可读剧本与评测项
├── 05_comprehensive.md       # Track E（E01–E10）完整可读剧本与评测项
├── items.jsonl               # 50 篇 Movie Bench 标准化评测集（已通过 load_benchmark_items 校验）
└── prompts/                  # 50 份可直接传给 --story-file 的纯文本 .txt 剧本
    ├── A_occlusion/          # A01–A10.txt
    ├── B_cut/                # B01–B10.txt
    ├── C_world/              # C01–C10.txt
    ├── D_time/               # D01–D10.txt
    └── E_composite/          # E01–E10.txt
```

### 运行单篇剧本（在 `code-for-movies-code` 仓库根目录）

```sh
python3 -m movie run --video-provider ark --story-file "/Users/master/Desktop/Code for Movies/movie_bench_prompts/prompts/A_occlusion/A01-library-bookshelf-return.txt"
```

### 批量评测校验（Dry-run / 正式评测）

```sh
python3 -m movie.eval_benchmark eval --items "/Users/master/Desktop/Code for Movies/movie_bench_prompts/items.jsonl" --benchmark-dir <YOUR_BENCHMARK_DIR> --dry-run
```
