import asyncio
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import joblib
from py_lpms import *
from delsys import *
from hr_device import *


class RealTimeEnergyPredictor:
    def __init__(self, model_path, scaler_X_path, scaler_y_path):
        # 加载模型和标准化器
        self.scaler_X = joblib.load(scaler_X_path)
        self.scaler_y = joblib.load(scaler_y_path)

        # 确定输入维度
        self.input_size = self.scaler_X.n_features_in_

        # 加载模型结构
        self.model = TransformerModel(
            input_size=self.input_size,
            d_model=64,
            nhead=4,
            num_layers=2
        )
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

        # 数据缓冲区
        self.data_buffer = {
            'hr': 0,  # 默认值
            'rr': 0,  # 默认值
            'imu1_accel': [0, 0, 0], 'imu1_gyro': [0, 0, 0], 'imu1_euler': [0, 0, 0],
            'imu2_accel': [0, 0, 0], 'imu2_gyro': [0, 0, 0], 'imu2_euler': [0, 0, 0],
            'emg1': 0, 'emg2': 0
        }

        # 预测历史
        self.prediction_history = []

    def update_sensor_data(self, sensor_type, data):
        """更新传感器数据"""
        if sensor_type == 'hr':
            if data[0] is not None:
                self.data_buffer['hr'] = data[0]
            if data[1] is not None:
                self.data_buffer['rr'] = data[1]
        elif sensor_type == 'imu1':
            if data is not None and len(data) == 9:
                self.data_buffer['imu1_accel'] = data[:3]
                self.data_buffer['imu1_gyro'] = data[3:6]
                self.data_buffer['imu1_euler'] = data[6:9]
        elif sensor_type == 'imu2':
            if data is not None and len(data) == 9:
                self.data_buffer['imu2_accel'] = data[:3]
                self.data_buffer['imu2_gyro'] = data[3:6]
                self.data_buffer['imu2_euler'] = data[6:9]
        elif sensor_type == 'emg':
            if data is not None and len(data) == 2:
                self.data_buffer['emg1'] = data[0]
                self.data_buffer['emg2'] = data[1]

    def predict_energy(self):
        """预测能耗"""
        # 构建特征向量
        features = []

        # HR数据
        features.extend([self.data_buffer['hr'], self.data_buffer['rr']])

        # IMU1数据
        features.extend(self.data_buffer['imu1_accel'])
        features.extend(self.data_buffer['imu1_gyro'])
        features.extend(self.data_buffer['imu1_euler'])

        # IMU2数据
        features.extend(self.data_buffer['imu2_accel'])
        features.extend(self.data_buffer['imu2_gyro'])
        features.extend(self.data_buffer['imu2_euler'])

        # EMG数据
        features.extend([self.data_buffer['emg1'], self.data_buffer['emg2']])

        # 转换为numpy数组并标准化
        features_array = np.array(features).reshape(1, -1)
        features_scaled = self.scaler_X.transform(features_array)

        # 转换为PyTorch张量
        features_tensor = torch.tensor(features_scaled, dtype=torch.float32)

        # 预测
        with torch.no_grad():
            prediction_scaled = self.model(features_tensor)
            prediction = self.scaler_y.inverse_transform(prediction_scaled.numpy())

        return prediction[0][0]


class IMUDataCollector:
    """IMU数据收集器 - 使用单次读取而非流式读取"""

    def __init__(self, dev, name):
        self.dev = dev
        self.name = name
        self.latest_data = None

    async def start_collecting(self):
        """开始收集数据"""
        while True:
            try:
                # 尝试读取单个数据包
                recv_byte = await asyncio.to_thread(self.dev.client.recv, self.dev.data_package_len)
                recv_data = await asyncio.to_thread(self.dev._unpack_data, recv_byte)

                if recv_data is not None:
                    (
                        basic_info,
                        timestamp_val,
                        gyro_x, gyro_y, gyro_z,
                        accel_x, accel_y, accel_z,
                        mag_x, mag_y, mag_z,
                        quater_w, quater_x, quater_y, quater_z,
                        euler_x, euler_y, euler_z,
                        linear_accel_x, linear_accel_y, linear_accel_z,
                    ) = recv_data

                    # 提取需要的特征
                    self.latest_data = [
                        accel_x, accel_y+1, accel_z,  # 加速度
                        gyro_x, gyro_y, gyro_z,  # 角速度
                        euler_x, euler_y, euler_z  # 欧拉角
                    ]

            except Exception as e:
                print(f"IMU数据读取错误: {e}")
                await asyncio.sleep(0.01)  # 短暂等待后重试

    def get_latest_data(self):
        """获取最新数据"""
        return self.latest_data

    def get_accel_norm(self):
        """计算加速度模值"""
        if self.latest_data is not None:
            accel = self.latest_data[:3]
            return np.sqrt(accel[0] ** 2 + accel[1] ** 2 + accel[2] ** 2)
        return 0

    def get_gyro_norm(self):
        """计算角速度模值"""
        if self.latest_data is not None:
            gyro = self.latest_data[3:6]
            return np.sqrt(gyro[0] ** 2 + gyro[1] ** 2 + gyro[2] ** 2)
        return 0


class EMGDataCollector:
    """EMG数据收集器 - 增加整流功能"""

    def __init__(self, emg_dev, apply_rectification=True):
        self.emg_dev = emg_dev
        self.latest_data = [0, 0]  # 默认值
        self.apply_rectification = apply_rectification  # 是否应用整流

    def _apply_rectification(self, emg_data):
        """应用整流处理 - 全波整流（取绝对值）"""
        if isinstance(emg_data, (list, np.ndarray)):
            return [abs(x) for x in emg_data]
        else:
            return abs(emg_data)

    async def start_collecting(self):
        """开始收集数据"""
        buffer_size = 10  # 缓冲区大小
        buffer = []

        while True:
            try:
                # 读取EMG数据
                t, data = await asyncio.to_thread(self.emg_dev.read)

                if data is not None and len(data) > 0:
                    # 取最新样本
                    latest_sample = data[-1] if len(data.shape) > 1 else data

                    # 应用整流处理
                    if self.apply_rectification:
                        processed_sample = self._apply_rectification(latest_sample)
                    else:
                        processed_sample = latest_sample

                    buffer.append(processed_sample)

                    # 保持缓冲区大小
                    if len(buffer) > buffer_size:
                        buffer.pop(0)

                    # 计算平均值作为当前值
                    if len(buffer) > 0:
                        avg_data = np.mean(buffer, axis=0)
                        self.latest_data = avg_data.tolist() if hasattr(avg_data, 'tolist') else [avg_data, avg_data]

            except Exception as e:
                print(f"EMG数据读取错误: {e}")
                await asyncio.sleep(0.01)

    def get_latest_data(self):
        """获取最新数据"""
        return self.latest_data


async def real_time_prediction():
    """实时预测主函数"""

    # 初始化预测器
    try:
        predictor = RealTimeEnergyPredictor(
            model_path='energy_transformer_model.pth',
            scaler_X_path='scaler_X.pkl',
            scaler_y_path='scaler_y.pkl'
        )
        print("预测器初始化成功")
    except Exception as e:
        print(f"预测器初始化失败: {e}")
        return

    # 连接设备
    print("连接设备中...")

    # 连接HR设备
    hr_dev = await scan_hr_device(dev_name='27222-1')  # 根据实际情况修改
    if hr_dev:
        await hr_dev.connect()
        await hr_dev.start()
        print("HR设备连接成功")
    else:
        print("未找到HR设备")
        return

    # 连接IMU设备
    lpms_devs = await scan_lpms_device()
    imu_devices = []
    imu_collectors = []

    for i, dev in enumerate(lpms_devs):
        try:
            dev._sync_connect()
            if dev.is_connected:
                imu_devices.append(dev)
                # 切换到流模式
                await dev.start()
                print(f"IMU设备 {dev.name} 连接成功")

                # 创建数据收集器
                collector = IMUDataCollector(dev, f"IMU{i + 1}")
                imu_collectors.append(collector)

        except Exception as e:
            print(f"连接IMU设备 {dev.name} 失败: {e}")

    if len(imu_devices) < 2:
        print("需要至少2个IMU设备")
        return

    # 连接EMG设备
    try:
        emg_dev = TrignoEMG(channel_range=(0, 1), time_per_read=0.1)  # 较短的时间
        emg_dev._initialize()
        emg_dev.start()
        print("EMG设备连接成功")

        # 创建EMG数据收集器，启用整流功能
        emg_collector = EMGDataCollector(emg_dev, apply_rectification=True)

    except Exception as e:
        print(f"EMG设备连接失败: {e}")
        return

    # 启动数据收集任务
    collection_tasks = []
    for i, collector in enumerate(imu_collectors):
        task = asyncio.create_task(collector.start_collecting())
        collection_tasks.append(task)
        print(f"启动IMU{i + 1}数据收集")

    emg_task = asyncio.create_task(emg_collector.start_collecting())
    collection_tasks.append(emg_task)
    print("启动EMG数据收集")
    print("EMG处理: 已启用全波整流(绝对值)")

    try:
        prediction_count = 0
        start_time = time.time()

        while True:
            cycle_start = time.time()

            # 更新HR数据
            hr_data = (hr_dev.current_hr, hr_dev.rr_interval)
            predictor.update_sensor_data('hr', hr_data)

            # 更新IMU数据
            imu1_data = None
            imu2_data = None
            for i, collector in enumerate(imu_collectors):
                imu_data = collector.get_latest_data()
                sensor_name = f"imu{i + 1}"
                predictor.update_sensor_data(sensor_name, imu_data)

                # 保存IMU数据用于显示
                if i == 0:
                    imu1_data = imu_data
                elif i == 1:
                    imu2_data = imu_data

            # 更新EMG数据
            emg_data = emg_collector.get_latest_data()
            predictor.update_sensor_data('emg', emg_data)

            # 预测能耗
            energy_pred = predictor.predict_energy()

            if energy_pred is not None:
                prediction_count += 1
                current_time = time.time() - start_time

                # 构建IMU数据显示字符串
                imu1_display = ""
                imu2_display = ""

                if imu1_data is not None:
                    imu1_accel_norm = np.sqrt(imu1_data[0] ** 2 + imu1_data[1] ** 2 + imu1_data[2] ** 2)
                    imu1_gyro_norm = np.sqrt(imu1_data[3] ** 2 + imu1_data[4] ** 2 + imu1_data[5] ** 2)
                    imu1_display = f" | IMU1加速度模: {imu1_accel_norm:.4f} | IMU1角速度模: {imu1_gyro_norm:.4f}"

                if imu2_data is not None:
                    imu2_accel_norm = np.sqrt(imu2_data[0] ** 2 + imu2_data[1] ** 2 + imu2_data[2] ** 2)
                    imu2_gyro_norm = np.sqrt(imu2_data[3] ** 2 + imu2_data[4] ** 2 + imu2_data[5] ** 2)
                    imu2_display = f" | IMU2加速度模: {imu2_accel_norm:.4f} | IMU2角速度模: {imu2_gyro_norm:.4f}"

                print(f"时间: {current_time:.2f}s | 预测能耗: {energy_pred:.4f} | "
                      f"HR: {hr_data[0]} | RR: {hr_data[1]} | "
                      f"EMG1: {emg_data[0]:.6f} | EMG2: {emg_data[1]:.6f}"
                      f"{imu1_display}{imu2_display}")

                predictor.prediction_history.append({
                    'timestamp': current_time,
                    'energy_pred': energy_pred,
                    'hr': hr_data[0],
                    'rr': hr_data[1],
                    'emg1': emg_data[0],
                    'emg2': emg_data[1],
                    'imu1_accel_norm': imu1_accel_norm if imu1_data is not None else 0,
                    'imu2_accel_norm': imu2_accel_norm if imu2_data is not None else 0,
                    'imu1_gyro_norm': imu1_gyro_norm if imu1_data is not None else 0,
                    'imu2_gyro_norm': imu2_gyro_norm if imu2_data is not None else 0,
                })

            # 控制预测频率（约200ms一次）
            cycle_time = time.time() - cycle_start
            sleep_time = max(0, 0.2 - cycle_time)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n停止实时预测...")
    except Exception as e:
        print(f"实时预测出错: {e}")
    finally:
        # 取消所有数据收集任务
        for task in collection_tasks:
            task.cancel()

        # 等待任务取消
        await asyncio.gather(*collection_tasks, return_exceptions=True)

        # 停止设备
        print("断开设备连接...")
        for dev in imu_devices:
            try:
                await dev.stop()
                print(f"IMU设备 {dev.name} 已停止")
            except Exception as e:
                print(f"停止IMU设备 {dev.name} 时出错: {e}")

        try:
            emg_dev.stop()
            print("EMG设备已停止")
        except Exception as e:
            print(f"停止EMG设备时出错: {e}")

        if hr_dev:
            try:
                await hr_dev.client.disconnect()
                print("HR设备已断开")
            except Exception as e:
                print(f"断开HR设备时出错: {e}")

        # 保存预测结果
        if predictor.prediction_history:
            df = pd.DataFrame(predictor.prediction_history)
            df.to_csv('predictions.csv', index=False)
            print(f"预测结果已保存到 predictions.csv，共{prediction_count}次预测")


if __name__ == "__main__":
    print("开始实时能耗预测...")
    asyncio.run(real_time_prediction())