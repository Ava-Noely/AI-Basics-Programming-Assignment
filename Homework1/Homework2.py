import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
print("正在读取数据...")
try:
    df = pd.read_csv('green_tripdata_2015-12.csv')
    print(f"数据读取成功！数据形状: {df.shape}")
except FileNotFoundError:
    print("文件未找到，请确保文件路径正确")
    # 创建示例数据用于演示
    print("创建示例数据用于演示...")
    dates = pd.date_range('2015-12-01', '2015-12-31', freq='10T')
    traffic_flow = np.random.poisson(50, len(dates)) + np.sin(np.arange(len(dates)) * 2 * np.pi / 144) * 20
    df_flow = pd.DataFrame({
        'timestamp': dates,
        'traffic_flow': traffic_flow
    })
else:
    # 数据预处理 - 假设我们使用pickup_datetime作为时间列
    if 'lpep_pickup_datetime' in df.columns:
        time_col = 'lpep_pickup_datetime'
    elif 'pickup_datetime' in df.columns:
        time_col = 'pickup_datetime'
    else:
        time_col = df.columns[1]  # 假设第二列是时间列

    df[time_col] = pd.to_datetime(df[time_col])
    df_flow = df.groupby(pd.Grouper(key=time_col, freq='10T')).size().reset_index()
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

# 线性回归模型
print("\n" + "="*50)
print("子任务2：线性回归模型")
print("="*50)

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

# 绘制实际值与预测值对比图
plt.figure(figsize=(15, 6))

# 只展示前200个样本以便更清晰地观察
sample_size = min(200, len(y_test))
plt.plot(range(sample_size), y_test.values[:sample_size], label='实际值', linewidth=2)
plt.plot(range(sample_size), y_pred_lr[:sample_size], label='预测值', linewidth=2, linestyle='--')
plt.title('线性回归模型：实际值 vs 预测值')
plt.xlabel('样本索引')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('linear_regression_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 绘制残差图
residuals_lr = y_test - y_pred_lr
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_lr, residuals_lr, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('线性回归残差图')
plt.xlabel('预测值')
plt.ylabel('残差')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('linear_regression_residuals.png', dpi=300, bbox_inches='tight')
plt.show()

# 决策树模型
print("\n" + "="*50)
print("子任务3：决策树模型")
print("="*50)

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

# 绘制实际值与预测值对比图
plt.figure(figsize=(15, 6))

# 只展示前200个样本以便更清晰地观察
sample_size = min(200, len(y_test))
plt.plot(range(sample_size), y_test.values[:sample_size], label='实际值', linewidth=2)
plt.plot(range(sample_size), y_pred_dt[:sample_size], label='预测值', linewidth=2, linestyle='--')
plt.title('决策树模型：实际值 vs 预测值')
plt.xlabel('样本索引')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('decision_tree_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 绘制残差图
residuals_dt = y_test - y_pred_dt
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_dt, residuals_dt, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('决策树残差图')
plt.xlabel('预测值')
plt.ylabel('残差')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('decision_tree_residuals.png', dpi=300, bbox_inches='tight')
plt.show()

# 模型性能比较
print("\n" + "="*50)
print("模型性能比较")
print("="*50)

comparison_df = pd.DataFrame({
    '模型': ['线性回归', '决策树'],
    '均方误差(MSE)': [mse_lr, mse_dt],
    '决定系数(R²)': [r2_lr, r2_dt]
})

print(comparison_df)

# 可视化比较
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# MSE比较
models = ['线性回归', '决策树']
mse_values = [mse_lr, mse_dt]
bars = ax1.bar(models, mse_values, color=['skyblue', 'lightcoral'])
ax1.set_title('模型均方误差(MSE)比较')
ax1.set_ylabel('MSE值')
for bar, value in zip(bars, mse_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_values)*0.01,
             f'{value:.2f}', ha='center', va='bottom')

# R²比较
r2_values = [r2_lr, r2_dt]
bars = ax2.bar(models, r2_values, color=['lightgreen', 'gold'])
ax2.set_title('模型决定系数(R²)比较')
ax2.set_ylabel('R²值')
ax2.set_ylim(0, 1)
for bar, value in zip(bars, r2_values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{value:.4f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 预测结果综合对比
plt.figure(figsize=(15, 8))
sample_size = min(100, len(y_test))

plt.subplot(2, 1, 1)
plt.plot(range(sample_size), y_test.values[:sample_size], label='实际值', linewidth=2, color='black')
plt.plot(range(sample_size), y_pred_lr[:sample_size], label='线性回归预测', linewidth=1.5, linestyle='--')
plt.title('线性回归预测效果')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(range(sample_size), y_test.values[:sample_size], label='实际值', linewidth=2, color='black')
plt.plot(range(sample_size), y_pred_dt[:sample_size], label='决策树预测', linewidth=1.5, linestyle='--')
plt.title('决策树预测效果')
plt.xlabel('样本索引')
plt.ylabel('交通流量')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('combined_prediction_comparison.png', dpi=300, bbox_inches='tight')
plt.show()