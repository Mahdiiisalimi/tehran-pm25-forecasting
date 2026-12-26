"""پیش‌بینی چندگامی PM2.5 تهران. اجرا: python main.py"""
import os, copy, requests, numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import Ridge

IN_LEN, OUT_LEN = 72, 72
EPOCHS = int(os.environ.get("EPOCHS", 15))
os.makedirs("data", exist_ok=True)

# ---------- دریافت داده ----------
if not os.path.exists("data/hourly_air.csv"):
    pd.read_csv("https://raw.githubusercontent.com/couzhei/air-pollution-analysis/main/hourly_air.csv").to_csv("data/hourly_air.csv", index=False)
if not os.path.exists("data/weather.csv"):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=180, params={
        "latitude": 35.70, "longitude": 51.40, "start_date": "2016-08-10", "end_date": "2021-08-10",
        "timezone": "Asia/Tehran",
        "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,precipitation,"
                  "wind_speed_10m,wind_direction_10m,boundary_layer_height"})
    r.raise_for_status()
    pd.DataFrame(r.json()["hourly"]).dropna(axis=1, how="all").to_csv("data/weather.csv", index=False)

# ---------- پیش‌پردازش ----------
air = pd.read_csv("data/hourly_air.csv")
s = air[air["station"] == "Sharif"].copy()
s.index = pd.to_datetime(s["date"], format="mixed") + pd.to_timedelta(s["hour"], unit="h")
pm = s.sort_index()["PM2.5"]
pm = pm.where(pm > 0)
pm = pm[~pm.index.duplicated()].asfreq("h")
df = pd.DataFrame({"pm25": pm.interpolate(limit=6, limit_area="inside")})
w = pd.read_csv("data/weather.csv", parse_dates=["time"]).set_index("time")
a = np.deg2rad(w.pop("wind_direction_10m"))
w["wind_sin"], w["wind_cos"] = np.sin(a), np.cos(a)
data = df.join(w)
data["pm25"] = np.log1p(data["pm25"])
h, d = 2*np.pi*data.index.hour/24, 2*np.pi*data.index.dayofyear/365.25
data["hour_sin"], data["hour_cos"] = np.sin(h), np.cos(h)
data["day_sin"], data["day_cos"] = np.sin(d), np.cos(d)
data["weekend"] = data.index.dayofweek.isin([3, 4]).astype(float)

TRAIN_END, VAL_END = pd.Timestamp("2019-08-10"), pd.Timestamp("2020-08-10")
train_part = data[data.index < TRAIN_END]
mean, std = train_part.mean(), train_part.std()
X = ((data - mean) / std).values.astype("float32")
y, times = X[:, 0], data.index
train_idx, val_idx, test_idx = [], [], []
for i in range(len(data) - IN_LEN - OUT_LEN + 1):
    mid, end = i + IN_LEN, i + IN_LEN + OUT_LEN
    if np.isnan(X[i:mid]).any() or np.isnan(y[mid:end]).any():
        continue
    if times[end-1] < TRAIN_END: train_idx.append(i)
    elif times[mid] >= TRAIN_END and times[end-1] < VAL_END: val_idx.append(i)
    elif times[mid] >= VAL_END: test_idx.append(i)
print("train/val/test:", len(train_idx), len(val_idx), len(test_idx))

def inverse(z): return np.expm1(z*std["pm25"] + mean["pm25"])
def get_windows(idx):
    return (np.stack([y[i:i+IN_LEN] for i in idx]),
            np.stack([y[i+IN_LEN:i+IN_LEN+OUT_LEN] for i in idx]))

rows = []
def evaluate(run, seed, pred_z):
    err = inverse(pred_z) - inverse(future_test)
    for hours in (24, 48, 72):
        e = err[:, :hours]
        rows.append((run, seed, hours, np.abs(e).mean(), np.sqrt((e**2).mean())))
        print(f"{run} seed={seed} {hours}h MAE={rows[-1][3]:.2f} RMSE={rows[-1][4]:.2f}")

# ---------- مدل‌های پایه ----------
past_train, future_train = get_windows(train_idx)
past_test, future_test = get_windows(test_idx)
evaluate("naive", 0, np.tile(past_test[:, -24:], (1, 3)))
evaluate("AR", 0, Ridge(alpha=10).fit(past_train, future_train).predict(past_test))

# ---------- مدل‌های عمیق ----------
Xt_full = torch.tensor(np.nan_to_num(X))
Xt = Xt_full

def batch(ids):
    return (torch.stack([Xt[i:i+IN_LEN] for i in ids]),
            torch.stack([Xt[i+IN_LEN:i+IN_LEN+OUT_LEN, 9:] for i in ids]),
            torch.stack([Xt[i+IN_LEN:i+IN_LEN+OUT_LEN, 0] for i in ids]))

class Seq2Seq(nn.Module):
    def __init__(self, kind, hidden=64):
        super().__init__()
        self.kind, n_in = kind, 14
        if kind == "cnnlstm":
            self.cnn = nn.Sequential(nn.Conv1d(14, 32, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
            n_in = 32
        rnn, cell = (nn.GRU, nn.GRUCell) if kind == "gru" else (nn.LSTM, nn.LSTMCell)
        self.encoder = rnn(n_in, hidden, batch_first=True)
        self.decoder = cell(6, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, past, ftime, target=None, tf=0.0):
        prev = past[:, -1, :1]
        if self.kind == "cnnlstm":
            past = self.cnn(past.transpose(1, 2)).transpose(1, 2)
        _, state = self.encoder(past)
        state = state[0] if self.kind == "gru" else (state[0][0], state[1][0])
        preds = []
        for k in range(OUT_LEN):
            state = self.decoder(torch.cat([prev, ftime[:, k]], 1), state)
            pred = prev + self.out(state if self.kind == "gru" else state[0])
            preds.append(pred)
            use_true = target is not None and np.random.rand() < tf
            prev = target[:, k:k+1] if use_true else pred
        return torch.cat(preds, 1)

class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(12*14, 64)
        self.pos = nn.Parameter(torch.zeros(1, 11, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, 0.2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(11*64, OUT_LEN)

    def forward(self, past, ftime, target=None, tf=0.0):
        z = self.encoder(self.embed(past.unfold(1, 12, 6).flatten(2)) + self.pos)
        return past[:, -1, :1] + self.head(z.flatten(1))

def predict(model, ids):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*batch(b)[:2]) for b in DataLoader(ids, 512)]).numpy()

def train_model(kind, seed=0, run=None):
    torch.manual_seed(seed); np.random.seed(seed)
    patch = kind == "patch"
    model = PatchModel() if patch else Seq2Seq(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    val_true = batch(val_idx)[2].numpy()
    best, wait = 1e9, 0
    for epoch in range(EPOCHS):
        model.train()
        for ids in DataLoader(train_idx[::2], 128, shuffle=True):
            past, ftime, target = batch(ids.tolist())
            out = model(past, ftime) if patch else model(past, ftime, target, max(0, 0.5-epoch*0.05))
            loss = nn.functional.huber_loss(out, target)
            opt.zero_grad(); loss.backward()
            if not patch: nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val = ((predict(model, val_idx) - val_true)**2).mean()
        print(f"{kind} seed={seed} epoch {epoch+1} val_mse={val:.4f}", flush=True)
        if val < best: best, wait, state = val, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait == 5: break
    model.load_state_dict(state)
    torch.save(state, f"data/{run or kind}_seed{seed}.pt")
    evaluate(run or kind, seed, predict(model, test_idx))
    return model

train_model("lstm"); train_model("gru")
for seed in (0, 1, 2):
    m = train_model("cnnlstm", seed)
    if seed == 0: best_model = m
    train_model("patch", seed)

# مطالعه حذفی: بدون هواشناسی
Xt = Xt_full.clone(); Xt[:, 1:9] = 0
for seed in (0, 1, 2):
    train_model("cnnlstm", seed, run="cnnlstm_noweather")
Xt = Xt_full

res = pd.DataFrame(rows, columns=["run", "seed", "hours", "MAE", "RMSE"])
res.to_csv("data/results.csv", index=False)
print(res.groupby(["run", "hours"])[["MAE", "RMSE"]].agg(["mean", "std"]).round(2))

# ---------- نمودارها و تحلیل خطا ----------
def save(name):
    plt.tight_layout(); plt.savefig(f"data/{name}.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
df.groupby(df.index.hour)["pm25"].mean().plot(ax=ax[0], marker="o", title="Average PM2.5 by hour")
df.groupby(df.index.month)["pm25"].mean().plot.bar(ax=ax[1], title="Average PM2.5 by month")
save("eda_hour_month")

pred, true = inverse(predict(best_model, test_idx)), inverse(future_test)
start = pd.DatetimeIndex([times[i+IN_LEN] for i in test_idx])
err = pred - true
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
ax[0].plot(range(1, 73), np.abs(err).mean(0)); ax[0].set_title("MAE by forecast hour")
pd.Series(np.abs(err[:, :24]).mean(1), index=start).groupby(start.month).mean().plot.bar(ax=ax[1], title="MAE (24h) by month")
worst = int(np.argmax(true[:, :24].mean(1)))
ax[2].plot(true[worst], label="true"); ax[2].plot(pred[worst], label="predicted"); ax[2].legend()
ax[2].set_title(f"Most polluted day: {start[worst].date()}")
save("error_analysis")
high = true[:, :24] > np.quantile(true, 0.9)
e = err[:, :24]
for name, m in (("high pollution", high), ("other hours", ~high)):
    print(f"{name}: MAE={np.abs(e[m]).mean():.2f} bias={e[m].mean():.2f}")

errors = np.abs(err).mean(1); order = np.argsort(errors)
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for axis, (name, q) in zip(ax, [("good", .1), ("typical", .5), ("bad", .9)]):
    i = order[int(len(order)*q)]
    axis.plot(true[i], label="actual"); axis.plot(pred[i], label="forecast"); axis.legend()
    axis.set_title(f"{name} | {start[i].date()} | MAE={errors[i]:.1f}")
save("examples")

past, ftime, target = batch(test_idx)
def mse(p):
    with torch.no_grad():
        out = torch.cat([best_model(p[i:i+512], ftime[i:i+512]) for i in range(0, len(p), 512)])
    return ((out-target)**2).mean().item()
base = mse(past)
perm = torch.randperm(len(past), generator=torch.Generator().manual_seed(0))
imp = {}
for j, name in enumerate(data.columns):
    shuffled = past.clone(); shuffled[:, :, j] = past[perm, :, j]
    imp[name] = mse(shuffled) - base
pd.Series(imp).sort_values().plot.barh(figsize=(8, 5), title="Permutation importance")
save("importance")
