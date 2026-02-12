import pandas as pd
from sklearn.ensemble import IsolationForest

# Load dataset
df = pd.read_csv("transactions.csv")

# Rule-based flagging
df['high_amount_flag'] = df['amount'] > 10000
df['rapid_txn_flag'] = df.groupby('account_id')['timestamp'].diff().dt.seconds < 60

# Anomaly detection
model = IsolationForest(contamination=0.02, random_state=42)
df['anomaly'] = model.fit_predict(df[['amount']])

df['suspicious'] = (df['high_amount_flag'] | df['rapid_txn_flag'] | (df['anomaly'] == -1))

print("Suspicious Transactions:")
print(df[df['suspicious']])
