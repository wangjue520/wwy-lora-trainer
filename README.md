# WWY LoRA 训练器

> **Linux / 云主机**：`./install.sh` 装环境，`./start.sh` 启动，详见 [README-Linux.md](README-Linux.md)。
> Windows 照旧双击 `启动LoRA训练器.bat`。

和 WWY 启动器同一套操作逻辑和界面风格的 LoRA 训练器。目前支持 **Anima**、**Krea 2**、**SDXL**（Illustrious / NoobAI / Pony 等）、**MOSS-Image**、**MiniMax H3**（视频 + 单帧图像）、**MiniMax H3 Image**、**Qwen-Image**（千问生图）、**Qwen-Image-Edit**（千问编辑）、**Qwen-Image-2.1**、**Z-Image** 和 **FLUX.2 Klein**，训练引擎是 kohya-ss 的官方实现（MOSS-Image 还可以切换到专用引擎；Qwen-Image-2.1 用可选引擎 DiffSynth-Studio）：

| 底模 | 引擎 | 训练脚本 |
|---|---|---|
| Anima（Cosmos-Predict2 2B + Qwen3-0.6B） | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | `anima_train_network.py` + `networks.lora_anima` |
| MOSS-Image（5B 单流 DiT + Qwen3.5-9B + FLUX.2 VAE；Base / SFT，官方分片或 ComfyUI 单文件，bf16 / int8 ConvRot） | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | `moss_image_train_network.py` + `networks.lora_generic`（官方预训练时间步分布、ConvRot INT8、8 GB 显卡用文本编码器分层卸载） |
| MOSS-Image（同上，模型设置里切换引擎；bf16 单文件 + 官方 VAE；**仅 Linux**，Windows 下不显示） | MOSS 专用引擎（[waw1w1/moss_image_trainer](https://github.com/waw1w1/moss_image_trainer)，已获作者同意整合在 `moss_trainer/`） | `moss_trainer.cli cache` → `train`（LyCORIS：LoRA / LoCon / LoHa / LoKr） |
| SDXL（单文件大模型，含 Illustrious / NoobAI / Pony / Animagine 等微调） | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | `sdxl_train_network.py` + `networks.lora`（v-pred 模型自动开 v-parameterization + zero terminal SNR） |
| Krea 2（12B MMDiT + Qwen3-VL-4B） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | `krea2_cache_latents.py` → `krea2_cache_text_encoder_outputs.py` → `krea2_train_network.py` |
| MiniMax H3 · 视频 LoRA（50 块单流 DiT + Qwen3-VL-32B + 视频 / 音频 VAE；FL2VA 主模型，bf16 / int8 ConvRot，full / pruned） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | `minimax_h3_cache_latents.py` → `minimax_h3_cache_text_encoder_outputs.py` → `minimax_h3_train_network.py`（文生视频 T2VA / 首尾帧 FL2VA；视频带音轨时连声音一起练；官方模型是 CFG 蒸馏的，损失方法三选一：guidance loss（默认）/ 训练适配器 / teacher matching） |
| MiniMax H3 · 图像 LoRA（同上，卡片下切换「训练类型」） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | 同上 + `--one_frame --video_only`（单帧模式，练出的 LoRA 出图、出视频都能用） |
| Qwen-Image（20B MMDiT + Qwen2.5-VL-7B；原版 / 2512，单文件或官方 diffusers 分片） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | `qwen_image_cache_latents.py` → `qwen_image_cache_text_encoder_outputs.py` → `qwen_image_train_network.py` |
| Qwen-Image-Edit（Edit / 2509 / 2511，自动判断版本） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | 同上 + `--model_version edit-2511` 等；训练集 = 目标图 + 同名编辑指令，原图放「原图文件夹」或训练集里的 `_原图` 子文件夹 |
| FLUX.2 Klein（4B / 9B，base 版；Qwen3 文本编码器 + FLUX.2 VAE；可带参考图） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | `flux_2_cache_latents.py` → `flux_2_cache_text_encoder_outputs.py` → `flux_2_train_network.py` + `networks.lora_flux_2`（`--model_version klein-base-4b` 等，自动判断） |
| Z-Image（通义 6B 单流 DiT + Qwen3-4B + FLUX VAE；推荐 Base 版） | [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | `zimage_cache_latents.py` → `zimage_cache_text_encoder_outputs.py` → `zimage_train_network.py` + `networks.lora_zimage` |
| MiniMax H3 Image（MiniMax 单独发布的 H3 图像模型：去掉音频流、6 步蒸馏；文生图 / 参考图编辑） | [AI Toolkit](https://github.com/ostris/ai-toolkit)（可选引擎，独立环境 `envs/ai-toolkit`） | `run.py` + `arch: minimax_h3_image`，训练时挂 ostris 的训练适配器（只在训练时生效）；训练器包一层显示进度、画 loss 曲线 |
| Qwen-Image-2.1（7B 单流 DiT + Qwen3-VL-8B + RGBA VAE；生图和编辑同一个模型） | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)（可选引擎，独立环境 `envs/diffsynth`） | `examples/qwen_image_21/model_training/train.py`（训练器包一层显示进度、画 loss 曲线） |

## 使用

### Windows 发行包

- **启动器集成版**。解压后保留 `WWY-LoRA-Trainer` 目录名，放到 WWY 启动器旁边，或在启动器的「环境部署 → LoRA 训练器」里选择该目录。启动器会识别预装的源码和便携 Python，使用自己的部署流程安装独立训练环境。已登记的训练器仍按原配置启动。
- **独立版**。完整解压后双击 `启动LoRA训练器.bat`。每次启动都会检查发行文件、Python、写入权限、磁盘、显卡和可用的 ComfyUI 资源，再打开本地网页（默认端口 28110）。首次可在「训练器设置」安装训练环境。独立版的设置、任务、AI 配置和训练环境都保存在自己的目录。
- 独立版会尝试发现本机 ComfyUI，直接读取已下载的模型，并用其 Python 环境运行 ComfyUI 对照出图。如果 Python 位宽、版本和 CUDA 版 PyTorch 符合要求，独立版可在部署时复制 PyTorch 到自己的环境，避免再下载大包。额外目录可在训练器设置里添加，也可设置 `WWY_COMFYUI_DIR`。
- 在 CMD 里可以在批处理后加 `--check` 只诊断，`--install` 安装训练环境，`--repair` 修复。启动和命令行部署的完整日志在 `data/deployment.log`，网页安装的日志在 `data/deployment-作业编号.log`，便携 Python 引导日志在 `data/startup-bootstrap.log`。把错误类别、退出码和脱敏后的末尾日志一起交给 AI，便于定位问题。
- 从本地工作区制作的发行包默认不从上游更新训练器本体，避免尚未发布的改动被覆盖。部署和修复训练环境仍使用包内固定的引擎版本与依赖设置。

双击 `启动LoRA训练器.bat`。第一次会自动下载便携版 Python（约 30 MB，不改系统），然后在浏览器打开界面（默认 http://127.0.0.1:28100）。
第一次训练前到「训练器设置 → 安装训练环境」装 PyTorch 和两个引擎（下载约 4 GB）。

侧边栏八个页面：

1. **启动训练**：当前配置摘要、保存位置、开始 / 加入队列 / 停止；多个任务排队依次训练；运行日志、loss 曲线；配置存档。**导入外部配置**：读取 kohya sd-scripts / musubi-tuner 的 TOML（含数据集配置）、kohya_ss GUI 的 JSON、秋叶 lora-scripts 的 TOML 和 train.sh / train.ps1、OneTrainer、ai-toolkit 的 YAML、SimpleTuner 的配置，训练命令行，或者练好的 LoRA 文件里记的训练参数，自动识别底模、换算成这里的参数；别的电脑上的模型路径按文件名在本机模型库里找；导入前逐项列出「当前 → 导入后」，勾选后才应用。**冻结**：保存完整训练状态后停下、释放显存（比如要玩游戏），点「继续」从那一步接着练；停止 / 失败的任务可以**一键续训**（有训练状态用状态，没有就从最后一轮的 LoRA 接着练）。目前 Anima、SDXL 支持。练好的 LoRA 一键**送到 WWY 启动器**（共享模型库按「底模/类型」放，或某个实例），示例图当预览图，触发词写进模型信息。
2. **模型设置**：选 Anima、Krea 2、SDXL 或 MOSS-Image，自动在电脑里找 WebUI / ComfyUI / WWY 启动器共享模型库，按文件内容（不是文件名）识别主模型、文本编码器、VAE，优先选 base 模型；SDXL 大模型很多，主模型用可搜索的选择器，按「官方底模 / Illustrious 系 / NoobAI 系 / v-pred / Pony 系 / 其他」分组（参考文件名、Civitai 信息和文件头里的 v-pred 标记）；下拉框只列出这个底模能用的文件，也可以自选；找不到时一键下载官方文件。
3. **高级参数**：按显存一键套用；梯度检查点在最上面；保存名称、训练集、每张图重复次数（不用改文件夹名）、轮数 / 总步数、保存间隔、批量、dim、alpha；实时计算总步数；学习率；其它高级设置。
4. **图片爬取**：从 Danbooru 按标签爬训练图并生成标签。标签框接入 [Danbooru 中英字典](https://github.com/wangjue520/danbooru-zh-dict)：中文 / 英文 / 别名都能搜，只能添加 D 站正式标签（别名自动换成正式名，拼错会提示正确写法）；过滤预设「人物 LoRA」（只要单人图）、「画风 LoRA」（去掉草图、线稿、截图等）、「通用去噪」。名额不够时自动把一部分标签、排序、黑名单改到本地处理，不会因为「标签太多」失败；开始前检查标签是否存在并给出纠正建议；可按分数 / 收藏全局精确排序、限制最小分辨率和分级；爬完一键设为训练集。
5. **标签反推**：WD14 / 本地自然语言（ToriiGate 0.5、JoyCaption Beta One、Qwen3-VL abliterated）/ WD14+自然语言混合 / API（OpenAI 兼容）；触发词。
   反推对象可以切换：**图片** / **视频**（Qwen3-VL 按时间抽帧看视频；或全模态模型 Qwen2.5-Omni-7B / Qwen3-Omni-30B 连声音一起听，音乐、环境声、人声写进 `sound:`；可选 Whisper 把对白转写成 H3 的 `<d>[语言] …</d>`；预设有 MiniMax H3 格式、详细、简短、练画风、中文）/ **编辑配对**（原图和目标图一起交给 Qwen3-VL 或 API，写出「把原图改成目标图」的编辑指令；多张原图按 Picture 1 / 2 指代；整批是同一种编辑时可以直接写统一指令）。
6. **标签编辑**：图片、标签或整个文件夹可以直接拖进来，加到当前训练集；反推完自动打开那组训练集；视频直接在右边播放（带声音、可拖动进度），编辑模型的训练集在目标图下面显示原图；自然语言描述可以切到「句子」视图按句删改、拖动排序，批量操作还有按句删除、开头加文字、结尾加一句、AI 改写；**触发词**：自动判断主触发词（出现最多的角色）、角色特征、服装（按出现比例或一张典型图片），主触发词放在每个标签文件最前面、其余标签顺序不变，可选精简掉特征标签；标签统计（点一下只看有 / 再点只看没有，可叠加）、子文件夹筛选、批量增删改（大小写和下划线 / 空格写法不同也认，自然语言句子不受影响，执行前显示会命中多少张）、多选合并编辑、常用标签、拖动排序、中英自动补全、键盘快捷键；**标签体检**：找出写法不统一、别名、疑似拼错、重复、人数矛盾、触发词不在最前、超长、编码不对（GBK / 带 BOM）的标签文件，能修的一键修；批量操作可以撤销到任意一步。
7. **训练中测试**：每 N 步用固定提示词和种子出一组图，表格对比各步数效果（Krea 2 可用 Turbo 8 步出图）。
8. **训练器设置**：一键更新、训练环境安装 / 修复、可选训练引擎（DiffSynth-Studio、AI Toolkit，各装在 `envs/` 下的独立环境，用到时再装）、国内 / 国外网络、端口、界面风格、显卡选择、训练集文件夹同步（爬图保存位置 / 标签反推 / 标签编辑 / 高级参数的训练集改一处全跟着变）等。

### 训练集管理（云端 / Linux）

在 Linux 上运行时，侧栏会多一页「训练集管理」：把图片或整个文件夹拖进网页就建成一套训练集，几十条线同时上传（仙宫云按连接限速，单线只有几十 KB/s），断了自动补传，同名同内容的跳过。每套训练集可以设为当前、改名、复制、打包下载、删除（先进回收站）；正在训练的那套不能改名和删除。

上传走 WebSocket，网页怎么打开都一样快：直接开仙宫云的网址，或者用 WWY 启动器的本机网页（界面在本机，不卡；文件直接传到云端）。

### 训练集怎么放

| 底模 / 训练方式 | 训练集文件夹里放什么 |
|---|---|
| 一般的图片底模（Anima、SDXL、Krea 2、MOSS、Qwen-Image、Z-Image、FLUX.2 Klein、H3 单帧图像、H3 Image） | 图片 + 同名 `.txt` 标签 / 描述 |
| 视频底模（MiniMax H3 视频） | 视频（mp4 / mov / webm …）+ 同名 `.txt` 描述。同名 `.wav` 或视频自带的音轨会一起练（H3 能学声音）。H3 的帧数是 17n+5（默认 124 帧 ≈ 5 秒）。素材太长、帧率不是 24 时先用「标签反推 → 视频工具」切片 / 转 24 fps |
| 编辑模型（Qwen-Image-Edit、Qwen-Image-2.1 编辑、FLUX.2 Klein 带原图） | 目标图（改好的样子）+ 同名 `.txt` 编辑指令；原图放在训练集里的 `_原图` 子文件夹，和目标图同名。多张原图用 `名字_0`、`名字_1` …。没有原图可以用「标签反推 → 编辑配对 → 自动造原图」从目标图生成（灰度 / 线稿 / 打码 / 模糊 / 降分辨率 / JPEG） |
| H3 参考图（Ref2VA） | 视频 + 同名 `.txt`；参考图 / 参考视频放在训练集里的 `_参考` 子文件夹，和视频同名（多个用 `名字_0`、`名字_1`） |

下划线开头的子文件夹（`_原图`、`_参考`、`_已移除` …）不会被当成训练图。

### 自动处理（不用管）

- 下载线路自动选择：每次下载模型 / 反推模型 / 字典 / pip 组件 / 引擎源码前，并行测速所有线路——下载源（HF 镜像 hf-mirror、HF 官方；GitHub 直连和几个加速代理；清华 / 阿里云 / 中科大 / 官方 pip 源）× 连接方式（直连、VPN 的系统代理、「训练器设置 → 网络」里填的代理）——挑最快的；连不上的线路（比如 VPN 关了但系统代理还开着）自动跳过。下载中出错会自动换下一条线路，已下好的部分不用重下。设置页可以一键测速看各线路速度。
- 大文件多连接下载：最多 8 条连接分段下载，国内单连接限速时快好几倍；停止、断网、关掉训练器都从断点接着下。
- 模型下载和 WWY 启动器共用一套引擎：HF 镜像、魔搭、HF 官方，直连和梯子一起测速，谁快走谁；直连连不上或更慢才走梯子。WD 反推模型在魔搭上用 sha256 和官方一致的同一份文件。

- 更新同步：训练器、训练引擎（sd-scripts / musubi-tuner）、训练环境的依赖三样版本绑定。`version.json` 的 `engines` 记着这个版本的训练器测试过的引擎提交号；「一键更新」先更新训练器本体，再用新代码把引擎切到对应版本、装好新的依赖、做环境检查。训练器不管怎么更新的（一键更新 / git pull / 手动覆盖），启动时发现引擎版本或依赖清单对不上就自动在后台同步，同步期间队列里的训练会等着。发布新版本前在训练环境里测好引擎后，用 `python -c "import envsetup; envsetup.pin_current()"`（在 app 目录下）把当前引擎版本写进 `version.json`。
- 透明底图片：爬图完成后和每次训练前自动改成白底（训练引擎直接丢掉透明通道会变成黑底），原图备份在 `data/透明底原图备份/`。开了「透明通道当 loss 遮罩」时不改。

### FP8 模型与开训检查

模型选择会按张量结构推荐同架构文件。同架构的非推荐精度可以选中，手动选文件时会显示检查结果。开训时会检查模型组件与格式，并在缓存训练集之前，用任务选中的显卡和训练环境验证计算精度。开启引擎的现场 FP8 量化时，也会验证 FP8 存储转换。

有的引擎只接受普通权重再现场量化。训练器可以把普通 FP8 和支持的标量缩放 FP8 单文件逐张量还原成任务目录中的临时 BF16 文件，训练后会清理。开训前请留出提示中所列的临时磁盘空间。FP8 分片、逐通道或块缩放，以及引擎无法读取的混合量化格式，要改用兼容权重。实际训练仍受显存、数据和引擎参数限制。

### 用同一次训练的 LoRA 对比两套底模

适用于 Anima、Anima 2.9B、MOSS-Image 的 sd-scripts 分支及 Krea 2。启用「训练中测试」，填写第 1 条提示词，再添加第 2 条，填第二套提示词并在该行选择同架构的对照底模，例如 Krea 2 Turbo。第 1 条用训练底模，第 2 条用指定底模，两张图使用同一个测试点的即时 LoRA。「跟随保存」可按存档轮次出样。「训练前出图」生成的是未经过本次更新的对照。自定义间隔可在没有单独保存 LoRA 的步数出样。

开训前可以一次设置好两条。启用普通训练中测试且第 1 条已填写时，也可开训后在结果区选择任务，点「编辑所选任务提示词」，从下一组起增删、更换第 2 条底模或提示词。使用整组模型替换或整组加速的任务，由引擎启动参数决定预览方式。要在这种配置下做两底模对照，先在待训练的配置中选好第 2 条。自选底模对照通过本机 ComfyUI 的 Python 环境运行，两条的采样实现可能有所不同。

### 报错处理

开训前自动体检（训练集空文件 / 损坏图片 / 缺标签、模型文件是否完整且选对、显存是否被占、硬盘空间）。只有练不起来的致命问题才会拦下等你处理；显存被占、测试提示词和标法对不上这类只写进日志提醒，照常开训。
训练失败时按日志识别报错，给出中文原因和可选的修复动作（结束占显存的程序、调低显存占用、重新下载损坏的模型、清理训练集、安装缺失组件、学习率减半……）。
**所有修复都会先列出要做的事（要删的文件、要结束的进程）并等你确认后才执行**；没法自动修的会说明原因和手动处理方法。

## 目录

```
启动LoRA训练器.bat   唯一入口
app/                 后端（只用 Python 标准库）
  models/            底模注册表：每个底模一个文件
  workers/           在训练环境里运行的子进程（反推）
web/                 界面
scripts/             便携 Python 下载脚本
运行时生成：python/ 便携 Python · env/ 训练环境 · engines/ 训练引擎 · models/ 下载的模型 · data/ 设置和队列 · output/ 默认保存位置
```

## 接入新的底模

在 `app/models/` 新建一个文件，继承 `ModelSpec`：

- `slots`：需要哪些模型文件（主模型 / 文本编码器 / VAE …），每个槽位接受哪些 `kind`（`app/safetensors_meta.py` 按文件内容识别），找不到时的官方下载地址
- `score()` / `accept()`：自动选择的优先级、哪些文件能用
- `params()`：参数表单（`common.py` 里有通用字段，按需覆盖默认值、追加专属字段）
- `vram_presets()`：显存预设
- `build_steps()`：生成训练命令（可以多步，例如先缓存再训练）

然后在 `app/models/__init__.py` 里注册。界面会自动出现新底模的卡片、模型槽位、参数表单和显存预设。
如果新底模需要新的模型结构识别，在 `safetensors_meta.classify()` 里加一个分支。
