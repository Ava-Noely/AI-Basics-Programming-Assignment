import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 子任务1
# 读取数据
print("正在读取数据...")
try:
    df = pd.read_csv("E:/Pycharm-Project/AIB/green_tripdata.csv")
    print(f"数据读取成功！数据形状: {df.shape}")
except FileNotFoundError:
    print("文件未找到，请确保文件路径正确")
else:
    # 数据预处理, 用pickup_datetime作为时间列
    if 'lpep_pickup_datetime' in df.columns:
        time_col = 'lpep_pickup_datetime'
    elif 'pickup_datetime' in df.columns:
        time_col = 'pickup_datetime'
    else:
        time_col = df.columns[1]  # 假设第二列是时间列

    df[time_col] = pd.to_datetime(df[time_col])
    df_flow = df.groupby(pd.Grouper(key=time_col, freq='10min')).size().reset_index()
    df_flow.columns = ['timestamp', 'traffic_flow']
    df_flow = df_flow.dropna()

print(f"预处理后的流量数据形状: {df_flow.shape}")

# 展示流量数据折线图
plt.figure(figsize=(15, 6))
plt.plot(df_flow['timestamp'], df_flow['traffic_flow'], linewidth=1)
plt.title('纽约市出租车流量时间序列（2015年12月）')
plt.xlabel('时间')
plt.ylabel('每10分钟流量')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('traffic_flow_timeseries.png', dpi=300, bbox_inches='tight')
plt.show()

# 准备特征工程
df_flow['hour'] = df_flow['timestamp'].dt.hour
df_flow['day_of_week'] = df_flow['timestamp'].dt.dayofweek
df_flow['day_of_month'] = df_flow['timestamp'].dt.day
df_flow['is_weekend'] = (df_flow['day_of_week'] >= 5).astype(int)

# 创建时间序列特征
df_flow['time_index'] = range(len(df_flow))

# 分割数据集
X = df_flow[['hour', 'day_of_week', 'day_of_month', 'is_weekend', 'time_index']]
y = df_flow['traffic_flow']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")

# 保存预处理后的数据
df_flow.to_csv('processed_traffic_data.csv', index=False)
print("数据预处理完成并已保存！")

# 子任务2
# 训练线性回归模型
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# 预测
y_pred_lr = lr_model.predict(X_test)

# 评估指标
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print(f"线性回归模型性能:")
print(f"均方误差 (MSE): {mse_lr:.2f}")
print(f"决定系数 (R²): {r2_lr:.4f}")

# 实际值与预测值对比图
plt.figure(figsize=(15, 6))
plt.plot(range(len(y_test)), y_test.values, label='实际值', linewidth=2)
plt.plot(range(len(y_test)), y_pred_lr, label='预测值', linewidth=2, linestyle='--')
plt.title('线性回归模型：实际值 vs 预测值')
plt.xlabel('样本索引')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('linear_regression_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 子任务3
# 训练决策树模型
dt_model = DecisionTreeRegressor(random_state=42, max_depth=10)
dt_model.fit(X_train, y_train)

# 预测
y_pred_dt = dt_model.predict(X_test)

# 评估指标
mse_dt = mean_squared_error(y_test, y_pred_dt)
r2_dt = r2_score(y_test, y_pred_dt)

print(f"决策树模型性能:")
print(f"均方误差 (MSE): {mse_dt:.2f}")
print(f"决定系数 (R²): {r2_dt:.4f}")

# 实际值与预测值对比图
plt.figure(figsize=(15, 6))
plt.plot(range(len(y_test)), y_test.values, label='实际值', linewidth=2)
plt.plot(range(len(y_test)), y_pred_dt, label='预测值', linewidth=2, linestyle='--')
plt.title('决策树模型：实际值 vs 预测值')
plt.xlabel('样本索引')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('decision_tree_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 模型性能比较
print("==========模型性能比较===========")

comparison_df = pd.DataFrame({
    '模型': ['线性回归', '决策树'],
    '均方误差(MSE)': [mse_lr, mse_dt],
    '决定系数(R²)': [r2_lr, r2_dt]
})
print(comparison_df)