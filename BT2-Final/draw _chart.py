import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
import numpy as np
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
df = pd.read_csv("dataset_zscore.csv")
df['price_billion'] = df['price'] / 1_000_000_000
price_limit = 30
size_limit = 200
df_filtered = df[(df['price_billion'] < price_limit) & (df['size'] < size_limit)].copy()

# -------------------------------
# 2. Biểu đồ phân bố tần suất giá bán
# -------------------------------
plt.figure(figsize=(10, 6))
sns.histplot(
    data=df_filtered,
    x='price_billion',
    kde=False,
    bins=30,
    color='darkblue',
    edgecolor='black',
    alpha=0.8
)
plt.gca().xaxis.set_major_formatter(
    ticker.FuncFormatter(lambda x, pos: f'{int(x)} Tỷ' if x >= 1 else f'{x:.1f} Tỷ')
)
plt.ylabel('Số lượng Giao dịch (Tần suất)', fontsize=12)
plt.xlabel('Giá Bán (Tỷ VNĐ)', fontsize=12)
plt.title('Phân Bố Tần Suất Giá Bán Bất Động Sản', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# -------------------------------
# 3. Biểu đồ giá bán theo diện tích
# -------------------------------
features_size = ['size', 'living_size']
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
for i, feature in enumerate(features_size):
    ax = axes[i]
    sns.scatterplot(
        x=df_filtered[feature],
        y=df_filtered['price_billion'],
        ax=ax,
        alpha=0.6,
        color='darkcyan',
        s=30
    )
    ax.set_title(f'Giá Bán với {feature.replace("_", " ").title()}', fontsize=14)
    ax.set_xlabel(feature.replace("_", " ").title() + ' (m²)', fontsize=12)
    ax.set_ylabel('Giá Bán (Tỷ VNĐ)', fontsize=12)
plt.tight_layout()
plt.show()

# -------------------------------
# 4. Biểu đồ giá bán theo số phòng và số tầng
# -------------------------------
features_room_floor = ['rooms', 'floors']
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
for i, feature in enumerate(features_room_floor):
    ax = axes[i]
    sns.scatterplot(
        x=df_filtered[feature],
        y=df_filtered['price_billion'],
        ax=ax,
        alpha=0.6,
        color='darkorange',
        s=30
    )
    ax.set_title(f'Giá Bán với {feature.replace("_", " ").title()}', fontsize=14)
    ax.set_xlabel(feature.replace("_", " ").title(), fontsize=12)
    ax.set_ylabel('Giá Bán (Tỷ VNĐ)', fontsize=12)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.tight_layout()
plt.show()

# -------------------------------
# 5. Biểu đồ vị trí địa lý (Longitude & Latitude)
# -------------------------------
# -------------------------------
# 5. Biểu đồ vị trí địa lý (Longitude & Latitude) có thanh màu
# -------------------------------
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    df_filtered['longitude'],
    df_filtered['latitude'],
    c=df_filtered['price_billion'],
    cmap='viridis',
    alpha=0.7,
    s=40
)
cbar = plt.colorbar(scatter)
cbar.set_label('Giá Bán (Tỷ VNĐ)', fontsize=12)
plt.title('Bản đồ Giá Bất Động Sản theo Vị trí Địa lý (Kinh độ & Vĩ độ)', fontsize=14, fontweight='bold')
plt.xlabel('Kinh độ (Longitude)', fontsize=12)
plt.ylabel('Vĩ độ (Latitude)', fontsize=12)
plt.tight_layout()
plt.show()
