"""Xử lý dữ liệu và huấn luyện theo Cay_quyet_dinh_TNGT.ipynb."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

CSV = Path(__file__).with_name("rta.csv")
TARGET = "Accident_severity"
LABELS = ["Slight Injury", "Serious Injury", "Fatal injury"]
VI = ["Thương nhẹ", "Thương nặng", "Tử vong"]
NUM = ["Number_of_vehicles_involved", "Hour"]
WEIGHTS = dict(zip(LABELS, [1, 4, 20]))
RATIO = 0.55
EXCLUDE = ["Number_of_casualties", "Casualty_class", "Sex_of_casualty",
           "Age_band_of_casualty", "Casualty_severity", "Work_of_casuality",
           "Fitness_of_casuality", "Cause_of_accident"]
TITLES = {"M1":"Cây mặc định", "M2":"Trọng số lớp", "M3":"Tối ưu và điều chỉnh ngưỡng"}
COL_NAMES = 'Thời điểm|Thứ trong tuần|Nhóm tuổi tài xế|Giới tính tài xế|Học vấn|Quan hệ tài xế với xe|Kinh nghiệm lái xe|Loại phương tiện|Chủ sở hữu xe|Số năm sử dụng xe|Lỗi kỹ thuật xe|Khu vực tai nạn|Làn đường và dải phân cách|Địa hình đường|Loại giao lộ|Vật liệu mặt đường|Tình trạng mặt đường|Ánh sáng|Thời tiết|Loại va chạm|Số xe liên quan|Số người thương vong|Chuyển động của xe|Nhóm nạn nhân|Giới tính nạn nhân|Nhóm tuổi nạn nhân|Mức độ thương tích|Nghề nghiệp nạn nhân|Thể trạng nạn nhân|Di chuyển của người đi bộ|Nguyên nhân|Mức độ tai nạn'.split('|')


def clean(frame, strict=False):
    df = frame.copy()
    for k in df.select_dtypes(include=["object","string"]):
        s = df[k].astype("string").str.strip()
        df[k] = s.mask(s.str.lower().isin(["", "na", "unknown", "?"]))
    if not strict:
        df = df.dropna(subset=[TARGET]).drop_duplicates().copy()
    if "Time" in df and "Hour" not in df:
        t = df.pop("Time")
        df["Hour"] = pd.to_datetime(t, format="%H:%M:%S", errors="coerce").dt.hour
        if strict and (df.Hour.isna() & t.notna()).any():
            raise ValueError("Cột Time cần có định dạng HH:MM:SS.")
    for k in NUM + ["Number_of_casualties"]:
        if k not in df or (strict and k not in NUM):
            continue
        x = pd.to_numeric(df[k],errors="coerce")
        ok = x.mod(1).eq(0) & (x.between(0,23) if k=="Hour" else x.ge(1))
        if strict and (df[k].notna() & ~ok.fillna(False)).any():
            raise ValueError(f"Kiểm tra {k}. Giờ từ 0 đến 23, số xe là số nguyên dương.")
        df[k] = x.where(ok).astype(float)
    return df


def prepare(df, cat):
    x = df.copy()
    x[cat] = x[cat].astype(object).where(x[cat].notna(), np.nan)
    return x


def decide(scores, ratio=1.0):
    # Giữ thứ tự lớp của sklearn để xử lý các trường hợp bằng điểm.
    pred = scores.idxmax(axis=1)
    if ratio != 1:
        pred = pred.mask(scores[LABELS[2]] >= ratio * scores[LABELS[:2]].max(axis=1), LABELS[2])
    return pred


def score(bundle, rows):
    return pd.DataFrame(bundle.pipe.predict_proba(rows), columns=bundle.pipe.classes_, index=rows.index)


def matrix(y, pred):
    return confusion_matrix(y, pred, labels=LABELS)


def report(cm):
    tp = cm.diagonal()
    actual, predicted = cm.sum(axis=1), cm.sum(axis=0)
    return pd.DataFrame({"Mức độ":VI, "Đúng":tp, "Bỏ sót":actual-tp, "Báo nhầm":predicted-tp,
                         "Precision":tp/np.maximum(predicted,1), "Recall":tp/np.maximum(actual,1),
                         "F1":2*tp/np.maximum(actual+predicted,1)})


def metrics(cm):
    t = report(cm)
    return {"Accuracy":cm.trace()/cm.sum(), "Precision_macro":t.Precision.mean(),
            "Recall_macro":t.Recall.mean(), "F1_macro":t.F1.mean(), "Fatal_recall":t.Recall.iloc[2]}


def train():
    raw = pd.read_csv(CSV)
    names = dict(zip(raw.columns, COL_NAMES))
    names["Hour"] = "Giờ xảy ra tai nạn"
    df = clean(raw)
    x = df.drop(columns=EXCLUDE+[TARGET])
    cat = x.columns.difference(NUM).tolist()
    x = prepare(x,cat)
    tr, te, y, v = train_test_split(x, df[TARGET], test_size=.2, stratify=df[TARGET], random_state=42)
    models = {}
    for key in TITLES:
        enc = Pipeline([("fill",SimpleImputer(strategy="constant",fill_value="Missing")),
                        ("one",OneHotEncoder(handle_unknown="ignore"))])
        prep = ColumnTransformer([("num",SimpleImputer(strategy="median"),NUM),("cat",enc,cat)])
        # Tham số được chọn từ 96 cấu hình trong notebook, không chạy lại GridSearchCV.
        cfg = dict(criterion="entropy",max_depth=8,min_samples_leaf=30) if key=="M3" else {}
        clf = DecisionTreeClassifier(**cfg,random_state=42,class_weight=None if key=="M1" else WEIGHTS)
        pipe = Pipeline([("prep",prep),("tree",clf)])
        start = perf_counter()
        pipe.fit(tr,y)
        b = SimpleNamespace(pipe=pipe,seconds=perf_counter()-start,clf=clf,prep=prep,
                            ratio=RATIO if key=="M3" else 1.)
        b.scores = score(b,te)
        b.pred = decide(b.scores,b.ratio)
        b.cm = matrix(v,b.pred)
        b.cats = dict(zip(cat,prep.named_transformers_["cat"]["one"].categories_))
        b.features = [(k,None) for k in NUM]+[(k,val) for k in cat for val in b.cats[k]]
        b.importance = pd.Series(clf.feature_importances_, index=[k for k,_ in b.features]).groupby(level=0).sum()
        models[key] = b
    return SimpleNamespace(raw=raw,df=df,names=names,x=x,tr=tr,te=te,y=y,v=v,models=models,cat=cat)


def batch(data, frame, key):
    if frame.empty:
        raise ValueError("Tệp chưa có hồ sơ.")
    df = frame.copy()
    df.columns = df.columns.str.strip()
    missing = [k for k in data.x if k not in df and not (k=="Hour" and "Time" in df)]
    if missing:
        raise ValueError("Thiếu cột: "+", ".join(missing))
    rows = prepare(clean(df, strict=True)[data.x.columns],data.cat)
    if rows.isna().all(axis=1).any():
        raise ValueError("Có dòng thiếu toàn bộ thông tin đầu vào.")
    b = data.models[key]
    unknown = sum((rows[k].notna() & ~rows[k].isin(b.cats[k])).sum() for k in data.cat)
    points = score(b,rows)
    output = frame.copy()
    output["Du_doan"] = decide(points,b.ratio).map(dict(zip(LABELS,VI)))
    for k in LABELS:
        output["Score_"+k] = points[k].round(6)
    return output,int(unknown),int(rows.isna().sum().sum())

