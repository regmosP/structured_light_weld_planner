# 协作机器人结构光无示教焊接算法原型

这个目录把技术方案拆成可运行的几何算法模块。它处理结构光三角测量、工件坐标、角接焊缝、焊枪姿态、TCP 标定和绕焊丝轴的连续角度选择。机器人品牌 SDK、控制器逆运动学、碰撞模型、焊机通信和安全互锁需要在目标工作站上接入；当前代码不连接或驱动真实机器人。

## 环境

需要 Python 3.10+ 和 NumPy 1.24+。程序命令从项目根目录运行。

## 角接焊缝路径

`plan-fillet` 接受 NPZ 点云，字段为 `plate_1_points_W`、`plate_2_points_W`、开放空间法向提示 `normal_1_hint_W` 和 `normal_2_hint_W`、焊接方向提示 `path_direction_hint_W`。点云需预先完成 ROI 与板面分割。路径方向决定行进角的正负方向。尺寸单位需一致，默认按毫米处理。

```powershell
python -m weld_vision.cli plan-fillet part_scan.npz --output output/waypoints.json --spacing 2 --work-angle-deg 0 --travel-angle-deg 0 --calibration calibration.json
```

标定 JSON 可含 `T_B_W`，并可同时含 `T_E_T`。缺少外参时只输出 W 中的姿态；程序不会假定 W 与 B 重合。

TCP 多姿态枢轴标定命令要求 NPZ 中有 `T_B_E_samples`、`wire_axis_E` 和 `x_reference_E`：

```powershell
python -m weld_vision.cli calibrate-tcp tcp_samples.npz --output output/tcp_calibration.json
```

它求 TCP 平移并构造 `T_E_T`。`wire_axis_E` 必须按本文定义指向焊缝；枢轴标定本身不能确定工具绕该轴的滚转方向，因此 `x_reference_E` 需要由光学 TCP 标定或已知工具基准给出。

## 算法模块

- `structured_light.py`：激光条纹中心质心提取、Brown–Conrady 镜头去畸变、相机射线与激光平面求交。
- `pipeline.py`：按每帧同步的机器人位姿，把结构光点云从传感器坐标变换到基座坐标。
- `localization.py`：RANSAC 平面拟合；从基准平面、基准原点和基准边方向求当件 `T_B_W`；也支持校验预标定工装的 `T_B_W`。
- `seam.py`：从已分割的两块板拟合平面并求交线，按两板共同覆盖范围生成焊缝采样点。
- `trajectory.py`：等弧长重采样；按 `−b` 作为指向焊缝的名义焊丝方向，先绕焊缝切向施加工作角，再绕旋转后的局部横向轴施加行进角。
- `calibration.py`：固定点多姿态 TCP 平移标定和工具坐标轴构造。
- `planner.py`：为每个焊缝点生成滚转角/逆运动学候选，再用动态规划联合选择连续序列，代价可接入关节限位、奇异位置、碰撞和线缆状态。

扫描重建后调用 `express_points_in_workpiece(points_B, T_B_W)` 把点云从 B 转到 W。眼在手扫描数据必须使用拍摄该条纹图像时同步的 `T_B_E`，否则机器人运动期间不同扫描帧会错位。

## 结构光三角测量数据格式

`weld-vision triangulate input.npz --output points_sensor.npz` 需要以下数组：

- `pixels_uv`: 亚像素条纹中心，形状 `(N, 2)`，像素顺序为 `(u, v)`。
- `camera_matrix`: 相机内参矩阵 `K`，形状 `(3, 3)`。
- `distortion`: 可选 Brown–Conrady 系数 `[k1, k2, p1, p2, k3]`。
- `laser_plane`: 传感器坐标系下平面 `[nx, ny, nz, d]`，满足 `n·p + d = 0`。

```powershell
python -m weld_vision.cli triangulate scan.npz --output points_sensor.npz
```

条纹中心提取函数 `stripe_centers_centroid()` 是一个基线实现，要求图像已裁 ROI、滤除背景并保留窄亮条纹。实际相机的曝光、滤光、弧光和飞溅情况通常需要调整图像处理方法。

## 坐标链和设备接入

所有变换遵循 `T_A_B` 把 B 坐标变换到 A。传感器在机器人末端时，每帧使用 `T_B_S = T_B_E @ T_E_S`。焊枪位姿转换为末端目标使用 `T_B_E = T_B_T @ inverse(T_E_T)`。

`optimize_roll_sequence()` 接受设备适配器提供的逆运动学回调：

```python
def inverse_kinematics(T_B_E):
    return robot.solve_ik(T_B_E)
```

再通过 `local_cost(q, T_B_E)` 和 `valid(q, T_B_E)` 接入机器人自身的关节限位、可达性、碰撞、奇异位置及线缆约束。`q_start` 为当前关节状态；优化器将其作为路径序列起点，并限制相邻点的滚转角变化。得到末端序列后，需按机器人厂商协议做低速空运行、确认 TCP/焊枪姿态和安全区域，再接入焊机工艺参数。

## 当前原型的边界

角接焊缝需要两块板的点云已分开；代码不会从任意未知点云自动识别所有接头类型。工件动态定位需要已知的基准原点、基准方向和法向朝向。工作角/行进角的正负号由具体接头、焊接方向和 WPS 确定。传感器时序、机器人实际精度、工具偏置、碰撞模型和安全 PLC 必须在目标设备上标定与验证。
