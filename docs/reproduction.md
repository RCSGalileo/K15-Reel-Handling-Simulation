# 复算与本地复现

## 只看统计结果

在仓库根目录使用 Python 3.10+ 执行 `python analyze.py` 和 `python -m unittest discover -s tests -v`。无需下载机器人模型或安装第三方依赖。结果表不含机器人关节序列、模型或照片。运行后用浏览器打开 [离线报告](../results/report.html)，或直接阅读 [覆盖图](coverage.svg)。

| 文件 | 字段或用途 |
|---|---|
| [tasks.csv](../results/tasks.csv) | 每行一个任务。layout 为供料组合，model 为盘型，post、layer 和 slot 从 1 起算。mode 表示空架或随机占用。 |
| initial / recommended 两组字段 | ok 为 0 或 1，phase 为未通过的代表阶段，travel_deg 为通过路径的四轴累计行程，frames 为复核采样数。 |
| [slots.csv](../results/slots.csv) | 两种工况各 195 行，每个布局单独记录该槽是否至少成功一次。 |
| [selection.json](../results/selection.json) | 6 个候选的位姿与统计。w 为入选编号，main 是主评分，secondary 是其他小盘平均通过率。 |
| [audit.json](../results/audit.json) | peaks 依次为下、中、上俯仰，转腰、净俯仰的峰值变化（度）及双肩中点高度变化（mm）。 |

统计脚本可以独立复算初始和推荐布局，其他 4 个入围方案只有汇总，参与排序比较。原始轨迹未发布，因此只用结果表无法独立重做碰撞复核。

## 使用自备模型重新求解

以下命令从仓库根目录进入 simulation 后运行。参考环境为 Linux x86-64、Python 3.12、g++（C++17）和 MuJoCo 4.2.0。原生窗口需要 OpenGL、GLFW 和 Noto Sans CJK 字体。浏览器需支持 WebGL。

1. 将**自行获得使用授权**的 K15-Air-2 URDF 放在 `simulation/source/k15-air-2.urdf`，网格按 URDF 引用放入 `source/`。文件名为 `package://<包名>/assets/...` 时，解析到 `source/assets/...`。模型需包含双侧平行夹爪、mimic 参数、关节范围、速度及碰撞网格。
2. 确认关节和连杆命名、顺序与 [solver.py](../simulation/solver.py) 和 [scene.py](../simulation/scene.py) 兼容。运动学向量包含腰部 4 轴、左侧 7 臂轴及 7 夹爪变量、右侧对应的 14 个变量，共 32 个量。夹持面和腰高公式针对该机构。更换机器人版本后应重新标定和测试。
3. 设置本地环境。首次导入求解模块自动编译两个 C++ 扩展。下面使用 Linux shell。

```bash
cd simulation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python compute.py '{"name":"probe","t":[390,-735,109,1220,-245,-5],"scope":"one","u":"ac","p":1,"mode":"empty","l":3,"i":25,"workers":1}'
```

该测试对应推荐布局、P1 普通七寸、中央 13 寸、空架、第 3 层 25 号。结果保存在 `trials/probe/`。t 按底盘 X、Y、朝向和弹簧架中心 X、Y、朝向排列，单位为 mm 和度。scope 可设为 one、post、all。每次使用新的任务名，避免与旧结果混合。

### 成对重算及回放

```bash
python reproduce.py --workers 4
python inspect_paths.py fine
python fetch_three.py
python server.py
```

- reproduce.py 读取归档的两组位姿，各跑 4,400 条任务。终端输出与存档的逐任务判定差异数。建议保留默认的 4 进程，最多 8 进程。若已有 trials/initial 或 trials/fine，请先将其移出。供料及几何参数位于 [five/config.yaml](../simulation/five/config.yaml)。
- 该命令会根据本地机器人模型生成三维资源。料盘外观使用参数化圆环近似，碰撞仍采用求解器的几何包络。若两组求解已完成，只需重建查看资源，可运行 `python prepare.py`。
- inspect_paths.py 对通过任务按组抽查碰撞和限幅，检查所有通过路径的起止位置、交接连续性及腰部变化。模型差异、平台浮点差异、求解库版本和搜索预算都可能影响复现结果。
- fetch_three.py 下载并校验 Three.js r160，保留了 [MIT 许可文本](../simulation/web/THREE-LICENSE.txt)。server.py 启动只监听回环地址的本机服务。用网页顶部控件调整初始位姿，也可拖动设备平移，按 Shift 拖动旋转。黄色和蓝色为预估，绿色和红色为已验证结果。
- 原生查看器单独执行 `python viewer.py`。选定拖动对象后，左键移动、右键旋转，切回视角模式可调整相机。网页和原生查看器共享求解规则。完整重算后本地结果会代替存档结果用于回放，网页的存档报告仍是公开的对照数据。

### 重做候选搜索

在 simulation 中依次运行 `python screen.py`、`python joint.py` 和 `python focus.py`。这三个批处理脚本各自使用 8 个进程，建议串行运行。输出的 JSONL 只用于粗筛。完整复核使用 compute.py 的 all 范围，以 [reach_rank.py](../simulation/reach_rank.py) 的排序规则比较。抽样分数不能作为完整任务通过率。

### Windows 说明

公开版不提供 DLL。可在 Linux 上安装 MinGW-w64 x86-64 工具链，在相同 Python 环境执行 `python build_windows.py`，将生成的 solver64.dll 放在 Windows x64 的 simulation 目录，使用 Python 3.12 x64 和 requirements.txt 对应版本。Windows 下原生运行尚未实测。DLL 与 MuJoCo ABI 绑定，不能任意更换版本。

### 数据边界

请将自备模型、原始图纸、本地生成的 scene.xml、scene.js、data.js、best.js、轨迹和缓存留在本地。生成后的网页资源包含可还原几何形状或运动的内容。不要将生成后的 web 目录直接发布为公开站点。项目不授予第三方模型的分发许可。
