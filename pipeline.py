"""
SmartCart Intelligence — Data Generation + ML Pipeline + SQL Analytics
Generates all data files and chart outputs needed by the web dashboard
"""

import pandas as pd
import numpy as np
import sqlite3
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from itertools import combinations
from collections import defaultdict
import warnings, os
warnings.filterwarnings('ignore')

OUT  = '/home/claude/smartcart/outputs'
DATA = '/home/claude/smartcart/data'
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

np.random.seed(42)
# ─────────────────────────────────────────────────────────────
# 1. GENERATE RICH E-COMMERCE DATASET
# ─────────────────────────────────────────────────────────────
n_customers = 1000
n_orders    = 8000

categories = ['Electronics','Clothing','Home & Kitchen','Books','Sports','Beauty','Toys','Grocery']
products = {
    'Electronics': ['Smartphone','Laptop','Earbuds','Smart Watch','Tablet','Charger','Camera'],
    'Clothing':    ['T-Shirt','Jeans','Jacket','Sneakers','Dress','Hoodie','Shorts'],
    'Home & Kitchen':['Mixer','Cookware Set','Pillow','Lamp','Knife Set','Air Fryer','Mug'],
    'Books':       ['Python Book','ML Handbook','Novel','Self Help','Finance Guide','History','Cookbook'],
    'Sports':      ['Yoga Mat','Dumbbells','Running Shoes','Cycling Helmet','Water Bottle','Skipping Rope'],
    'Beauty':      ['Face Wash','Sunscreen','Moisturizer','Lipstick','Shampoo','Perfume'],
    'Toys':        ['Lego Set','Board Game','RC Car','Puzzle','Action Figure','Doll'],
    'Grocery':     ['Rice','Dal','Oil','Tea','Coffee','Biscuits','Oats'],
}
prices = {
    'Electronics':[8999,52999,2499,14999,24999,799,34999],
    'Clothing':   [499,1499,2999,2199,1999,1299,699],
    'Home & Kitchen':[3499,5999,899,1299,2499,6999,299],
    'Books':      [599,899,349,449,799,549,499],
    'Sports':     [999,3999,4999,2499,599,349],
    'Beauty':     [299,449,599,499,699,1999],
    'Toys':       [2999,1499,3999,899,599,1299],
    'Grocery':    [99,149,179,249,299,89,199],
}
regions = ['North','South','East','West','Central']
channels = ['Mobile App','Website','Retail Store']

# Customers
cust = pd.DataFrame({
    'customer_id':   [f'C{i:04d}' for i in range(1, n_customers+1)],
    'age':           np.random.randint(18, 65, n_customers),
    'gender':        np.random.choice(['Male','Female'], n_customers, p=[0.52,0.48]),
    'region':        np.random.choice(regions, n_customers, p=[0.25,0.22,0.18,0.20,0.15]),
    'channel':       np.random.choice(channels, n_customers, p=[0.50,0.35,0.15]),
    'loyalty_years': np.random.randint(0, 8, n_customers),
    'total_spent':   np.round(np.random.lognormal(9, 1.2, n_customers), 2),
})

# Orders (Jan 2023 – Dec 2024)
dates = pd.date_range('2023-01-01','2024-12-31', periods=n_orders)
order_cats = np.random.choice(categories, n_orders, p=[0.20,0.15,0.15,0.10,0.12,0.10,0.08,0.10])

rows = []
for i in range(n_orders):
    cat  = order_cats[i]
    pidx = np.random.randint(0, len(products[cat]))
    prod = products[cat][pidx]
    base = prices[cat][pidx]
    qty  = np.random.choice([1,2,3,4,5], p=[0.55,0.25,0.12,0.05,0.03])
    disc = np.random.choice([0,0.05,0.10,0.15,0.20], p=[0.40,0.25,0.20,0.10,0.05])
    rev  = round(base * qty * (1 - disc), 2)
    cid  = np.random.choice(cust['customer_id'])
    rows.append({
        'order_id':    f'ORD{i+1:05d}',
        'customer_id': cid,
        'date':        dates[i].date(),
        'month':       dates[i].month,
        'year':        dates[i].year,
        'category':    cat,
        'product':     prod,
        'quantity':    qty,
        'unit_price':  base,
        'discount':    disc,
        'revenue':     rev,
        'region':      np.random.choice(regions, p=[0.25,0.22,0.18,0.20,0.15]),
        'channel':     np.random.choice(channels, p=[0.50,0.35,0.15]),
        'rating':      np.random.choice([1,2,3,4,5], p=[0.03,0.07,0.15,0.40,0.35]),
    })

orders = pd.DataFrame(rows)
orders['date'] = pd.to_datetime(orders['date'])
cust.to_csv(f'{DATA}/customers.csv', index=False)
orders.to_csv(f'{DATA}/orders.csv', index=False)
print(f"✅ Dataset: {len(orders)} orders, {len(cust)} customers")

# ─────────────────────────────────────────────────────────────
# 2. SQL ANALYTICS via SQLite
# ─────────────────────────────────────────────────────────────
conn = sqlite3.connect(f'{DATA}/smartcart.db')
cust.to_sql('customers',   conn, if_exists='replace', index=False)
orders.to_sql('orders',    conn, if_exists='replace', index=False)
print("✅ SQLite DB created")

sql_results = {}

# Monthly revenue
sql_results['monthly_revenue'] = pd.read_sql("""
    SELECT year, month,
           ROUND(SUM(revenue),2)   AS revenue,
           COUNT(order_id)         AS orders,
           ROUND(AVG(revenue),2)   AS avg_order_value
    FROM orders GROUP BY year, month ORDER BY year, month
""", conn)

# Category performance
sql_results['category'] = pd.read_sql("""
    SELECT category,
           ROUND(SUM(revenue),2)   AS revenue,
           COUNT(*)                AS orders,
           ROUND(AVG(rating),2)    AS avg_rating,
           ROUND(AVG(discount)*100,1) AS avg_discount_pct
    FROM orders GROUP BY category ORDER BY revenue DESC
""", conn)

# Regional performance
sql_results['region'] = pd.read_sql("""
    SELECT region,
           ROUND(SUM(revenue),2)   AS revenue,
           COUNT(DISTINCT customer_id) AS unique_customers,
           ROUND(AVG(revenue),2)   AS avg_order
    FROM orders GROUP BY region ORDER BY revenue DESC
""", conn)

# Top products
sql_results['top_products'] = pd.read_sql("""
    SELECT product, category,
           ROUND(SUM(revenue),2) AS revenue,
           SUM(quantity) AS units_sold,
           ROUND(AVG(rating),2) AS rating
    FROM orders GROUP BY product ORDER BY revenue DESC LIMIT 10
""", conn)

# Channel analysis
sql_results['channel'] = pd.read_sql("""
    SELECT channel,
           ROUND(SUM(revenue),2) AS revenue,
           COUNT(*) AS orders,
           ROUND(AVG(revenue),2) AS avg_order
    FROM orders GROUP BY channel ORDER BY revenue DESC
""", conn)

conn.close()
for k,v in sql_results.items():
    v.to_csv(f'{DATA}/sql_{k}.csv', index=False)
print("✅ SQL analytics complete")

# ─────────────────────────────────────────────────────────────
# 3. ML: CHURN PREDICTION
# ─────────────────────────────────────────────────────────────
# Build customer features
cust_features = orders.groupby('customer_id').agg(
    total_orders=('order_id','count'),
    total_revenue=('revenue','sum'),
    avg_order_value=('revenue','mean'),
    avg_rating=('rating','mean'),
    unique_categories=('category','nunique'),
    last_order_days=('date', lambda x: (orders['date'].max()-x.max()).days),
).reset_index()

cf = cust.merge(cust_features, on='customer_id', how='left').fillna(0)
churn_prob = (
    0.3*(cf['last_order_days']>120).astype(float) +
    0.2*(cf['total_orders']<3).astype(float) +
    0.2*(cf['avg_rating']<3).astype(float) +
    0.15*(cf['loyalty_years']<2).astype(float) +
    np.random.uniform(-0.05,0.1,len(cf))
)
cf['churned'] = (np.random.rand(len(cf)) < churn_prob.clip(0.05,0.9)).astype(int)

le = LabelEncoder()
cf['gender_enc']  = le.fit_transform(cf['gender'])
cf['region_enc']  = le.fit_transform(cf['region'])
cf['channel_enc'] = le.fit_transform(cf['channel'])

feats = ['age','loyalty_years','total_orders','total_revenue','avg_order_value',
         'avg_rating','unique_categories','last_order_days','gender_enc','region_enc','channel_enc']
X, y = cf[feats], cf['churned']
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

rf = RandomForestClassifier(n_estimators=150, random_state=42)
rf.fit(Xtr, ytr)
yp = rf.predict(Xte)
yprob = rf.predict_proba(Xte)[:,1]
auc = roc_auc_score(yte, yprob)
print(f"✅ Churn model AUC: {auc:.4f}")
print(classification_report(yte, yp, target_names=['Active','Churned']))

cf['churn_probability'] = rf.predict_proba(X)[:,1].round(3)
cf['churn_risk'] = pd.cut(cf['churn_probability'],
                           bins=[0,0.3,0.6,1.0],
                           labels=['Low','Medium','High'])
cf[['customer_id','churn_probability','churn_risk','churned']].to_csv(f'{DATA}/churn_scores.csv',index=False)

feat_imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)

# ─────────────────────────────────────────────────────────────
# 4. ML: REVENUE FORECASTING
# ─────────────────────────────────────────────────────────────
monthly = sql_results['monthly_revenue'].copy()
monthly['t'] = range(len(monthly))
monthly['month_sin'] = np.sin(2*np.pi*monthly['month']/12)
monthly['month_cos'] = np.cos(2*np.pi*monthly['month']/12)

Xf = monthly[['t','month_sin','month_cos']]
yf = monthly['revenue']
gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
gbr.fit(Xf, yf)

# Forecast next 6 months
future_months = []
last_t = monthly['t'].max()
for i in range(1,7):
    t = last_t+i
    m = ((monthly['month'].iloc[-1]-1+i) % 12)+1
    future_months.append({'t':t,'month':m,
        'month_sin':np.sin(2*np.pi*m/12),
        'month_cos':np.cos(2*np.pi*m/12)})
future_df = pd.DataFrame(future_months)
future_df['revenue'] = gbr.predict(future_df[['t','month_sin','month_cos']]).round(2)
future_df['year']    = 2025
future_df.to_csv(f'{DATA}/forecast.csv', index=False)
print(f"✅ Forecast for next 6 months generated")

# ─────────────────────────────────────────────────────────────
# 5. MARKET BASKET ANALYSIS
# ─────────────────────────────────────────────────────────────
# Group categories per customer per month
baskets = orders.groupby(['customer_id','year','month'])['category'].apply(list).reset_index()
pair_counts = defaultdict(int)
total_baskets = len(baskets)
for _, row in baskets.iterrows():
    cats = list(set(row['category']))
    if len(cats) >= 2:
        for pair in combinations(sorted(cats), 2):
            pair_counts[pair] += 1

mba = pd.DataFrame([(a,b,c) for (a,b),c in pair_counts.items()],
                   columns=['item_a','item_b','count'])
mba['support'] = (mba['count']/total_baskets*100).round(2)
mba = mba.sort_values('support', ascending=False).head(15)
mba.to_csv(f'{DATA}/market_basket.csv', index=False)
print(f"✅ Market basket: top {len(mba)} pairs")

# ─────────────────────────────────────────────────────────────
# 6. GENERATE ALL CHARTS
# ─────────────────────────────────────────────────────────────
DARK_BG  = '#0f1117'
CARD_BG  = '#1a1d2e'
ACCENT1  = '#6c63ff'
ACCENT2  = '#ff6584'
ACCENT3  = '#43e97b'
ACCENT4  = '#f7971e'
TEXT     = '#e0e0e0'
plt.rcParams.update({'figure.facecolor':DARK_BG,'axes.facecolor':CARD_BG,
                     'text.color':TEXT,'axes.labelcolor':TEXT,
                     'xtick.color':TEXT,'ytick.color':TEXT,
                     'axes.edgecolor':'#2a2d3e','grid.color':'#2a2d3e',
                     'font.size':11})

# Chart 1: Revenue Trend + Forecast
fig, ax = plt.subplots(figsize=(14,5))
mr = sql_results['monthly_revenue']
mr['label'] = mr['year'].astype(str)+'-'+mr['month'].astype(str).str.zfill(2)
ax.fill_between(range(len(mr)), mr['revenue']/1e6, alpha=0.3, color=ACCENT1)
ax.plot(range(len(mr)), mr['revenue']/1e6, color=ACCENT1, lw=2.5, label='Actual Revenue')
fx = list(range(len(mr), len(mr)+len(future_df)))
ax.fill_between(fx, future_df['revenue']/1e6, alpha=0.2, color=ACCENT3)
ax.plot(fx, future_df['revenue']/1e6, color=ACCENT3, lw=2.5, linestyle='--', label='Forecast (ML)')
ax.axvline(len(mr)-1, color='#555', linestyle=':', lw=1.5)
ax.set_title('Monthly Revenue Trend & ML Forecast', fontsize=14, fontweight='bold', color=TEXT, pad=15)
ax.set_ylabel('Revenue (₹ Millions)')
ax.set_xticks(range(0,len(mr),3))
ax.set_xticklabels([mr['label'].iloc[i] for i in range(0,len(mr),3)], rotation=30, ha='right', fontsize=9)
ax.legend(framealpha=0.2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT}/chart_revenue_trend.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("✅ Chart 1: Revenue Trend")

# Chart 2: Category Performance
fig, axes = plt.subplots(1,2, figsize=(14,5))
cat = sql_results['category']
colors = [ACCENT1,ACCENT2,ACCENT3,ACCENT4,'#a78bfa','#34d399','#fbbf24','#f87171']
bars = axes[0].barh(cat['category'], cat['revenue']/1e6, color=colors, edgecolor='none')
axes[0].set_title('Revenue by Category (₹M)', fontweight='bold')
axes[0].set_xlabel('Revenue (₹ Millions)')
axes[0].invert_yaxis()
for bar, val in zip(bars, cat['revenue']):
    axes[0].text(val/1e6+0.1, bar.get_y()+bar.get_height()/2,
                 f'₹{val/1e6:.1f}M', va='center', fontsize=9, color=TEXT)

axes[1].scatter(cat['avg_rating'], cat['revenue']/1e6, s=cat['orders']/5,
                color=colors, alpha=0.85, edgecolors='white', lw=0.5)
for i, row in cat.iterrows():
    axes[1].annotate(row['category'], (row['avg_rating'], row['revenue']/1e6),
                     fontsize=8, ha='center', va='bottom', color=TEXT, alpha=0.9)
axes[1].set_title('Rating vs Revenue (bubble = orders)', fontweight='bold')
axes[1].set_xlabel('Average Rating')
axes[1].set_ylabel('Revenue (₹M)')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT}/chart_category.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("✅ Chart 2: Category")

# Chart 3: Churn Analysis
fig, axes = plt.subplots(1,3, figsize=(16,5))
risk_counts = cf['churn_risk'].value_counts()
axes[0].pie(risk_counts, labels=risk_counts.index,
            autopct='%1.1f%%', colors=[ACCENT3,ACCENT4,ACCENT2],
            wedgeprops=dict(edgecolor=DARK_BG, lw=2), startangle=90)
axes[0].set_title('Customer Churn Risk Distribution', fontweight='bold')

axes[1].barh(feat_imp.index[:8], feat_imp.values[:8],
             color=[ACCENT1]*8, edgecolor='none')
axes[1].set_title('Top Churn Predictors\n(Feature Importance)', fontweight='bold')
axes[1].set_xlabel('Importance Score')
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3, axis='x')

churn_region = cf.groupby('region')['churned'].mean()*100
bars3 = axes[2].bar(churn_region.index, churn_region.values,
                    color=colors[:len(churn_region)], edgecolor='none')
axes[2].set_title('Churn Rate by Region (%)', fontweight='bold')
axes[2].set_ylabel('Churn Rate (%)')
for bar, val in zip(bars3, churn_region.values):
    axes[2].text(bar.get_x()+bar.get_width()/2, val+0.3, f'{val:.1f}%',
                 ha='center', fontsize=9, color=TEXT)
axes[2].grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{OUT}/chart_churn.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("✅ Chart 3: Churn")

# Chart 4: Market Basket
fig, ax = plt.subplots(figsize=(12,6))
top_pairs = mba.head(10)
pair_labels = [f"{r['item_a']} ↔ {r['item_b']}" for _, r in top_pairs.iterrows()]
bars4 = ax.barh(pair_labels, top_pairs['support'],
                color=[ACCENT1,ACCENT2,ACCENT3,ACCENT4,'#a78bfa','#34d399',
                       '#fbbf24','#f87171','#60a5fa','#c084fc'],
                edgecolor='none')
ax.set_title('Market Basket Analysis — Top Product Pair Associations', fontsize=13, fontweight='bold')
ax.set_xlabel('Support (% of baskets)')
ax.invert_yaxis()
for bar, val in zip(bars4, top_pairs['support']):
    ax.text(val+0.01, bar.get_y()+bar.get_height()/2,
            f'{val:.2f}%', va='center', fontsize=9, color=TEXT)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(f'{OUT}/chart_basket.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("✅ Chart 4: Market Basket")

# Chart 5: Regional & Channel Heatmap
fig, axes = plt.subplots(1,2, figsize=(14,5))
reg = sql_results['region']
ch  = sql_results['channel']

bars5 = axes[0].bar(reg['region'], reg['revenue']/1e6,
                    color=[ACCENT1,ACCENT2,ACCENT3,ACCENT4,'#a78bfa'], edgecolor='none')
axes[0].set_title('Revenue by Region (₹M)', fontweight='bold')
axes[0].set_ylabel('Revenue (₹ Millions)')
for bar, val in zip(bars5, reg['revenue']):
    axes[0].text(bar.get_x()+bar.get_width()/2, val/1e6+0.1,
                 f'₹{val/1e6:.1f}M', ha='center', fontsize=9, color=TEXT)
axes[0].grid(True, alpha=0.3, axis='y')

wedges, texts, autotexts = axes[1].pie(
    ch['revenue'], labels=ch['channel'], autopct='%1.1f%%',
    colors=[ACCENT1,ACCENT2,ACCENT3],
    wedgeprops=dict(edgecolor=DARK_BG, lw=2), startangle=90)
axes[1].set_title('Revenue by Sales Channel', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/chart_regional.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("✅ Chart 5: Regional & Channel")

# ── Save key metrics JSON for dashboard ──────────────────────
metrics = {
    "total_revenue":    round(orders['revenue'].sum(), 2),
    "total_orders":     len(orders),
    "unique_customers": orders['customer_id'].nunique(),
    "avg_order_value":  round(orders['revenue'].mean(), 2),
    "churn_rate":       round(cf['churned'].mean()*100, 1),
    "high_risk_customers": int((cf['churn_risk']=='High').sum()),
    "top_category":     sql_results['category'].iloc[0]['category'],
    "top_region":       sql_results['region'].iloc[0]['region'],
    "auc_score":        round(auc, 4),
    "forecast_next_month": round(float(future_df['revenue'].iloc[0]), 2),
}
with open(f'{DATA}/metrics.json','w') as f:
    json.dump(metrics, f, indent=2)

print("\n" + "="*55)
print("📊 KEY METRICS")
print("="*55)
for k,v in metrics.items():
    print(f"  {k:30s}: {v}")
print("\n🎉 All pipeline steps complete!")
