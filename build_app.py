"""Chạy python build_app.py cạnh rta.csv và dashboard.template.html để tạo ứng dụng ngoại tuyến."""
from pathlib import Path
import os, time, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
os.chdir(Path(__file__).resolve().parent)
target='Accident_severity'
labels=['Slight Injury','Serious Injury','Fatal injury']
raw=pd.read_csv('rta.csv')
df=raw.copy()
for k in df.select_dtypes(include=['object','string']):
    s=df[k].astype('string').str.strip()
    df[k]=s.mask(s.str.lower().isin(['','na','unknown','?']))
df=df.dropna(subset=[target]).drop_duplicates().copy()
df['Hour']=pd.to_datetime(df.pop('Time'),format='%H:%M:%S',errors='coerce').dt.hour
num=['Number_of_vehicles_involved','Hour']
for k in [num[0],'Number_of_casualties']:
    x=pd.to_numeric(df[k],errors='coerce')
    df[k]=x.where(x.ge(1)&x.mod(1).eq(0))
excluded=['Number_of_casualties','Casualty_class','Sex_of_casualty','Age_band_of_casualty',
          'Casualty_severity','Work_of_casuality','Fitness_of_casuality','Cause_of_accident']
X=df.drop(columns=excluded+[target])
cat=X.columns.difference(num).tolist()
X[cat]=X[cat].astype(object).where(X[cat].notna(),float('nan'))
T,E,y,v=train_test_split(X,df[target],test_size=.2,stratify=df[target],random_state=42)
keys=list(X)
names=dict(zip(raw.columns,'Thời điểm|Thứ trong tuần|Nhóm tuổi tài xế|Giới tính tài xế|Học vấn|Quan hệ tài xế với xe|Kinh nghiệm lái xe|Loại phương tiện|Chủ sở hữu xe|Số năm sử dụng xe|Lỗi kỹ thuật xe|Khu vực tai nạn|Làn đường và dải phân cách|Địa hình đường|Loại giao lộ|Vật liệu mặt đường|Tình trạng mặt đường|Ánh sáng|Thời tiết|Loại va chạm|Số xe liên quan|Số người thương vong|Chuyển động của xe|Nhóm nạn nhân|Giới tính nạn nhân|Nhóm tuổi nạn nhân|Mức độ thương tích|Nghề nghiệp nạn nhân|Thể trạng nạn nhân|Di chuyển của người đi bộ|Nguyên nhân|Mức độ tai nạn'.split('|')))
names['Hour']='Giờ xảy ra tai nạn'
counts={}
for k in keys:
    z=pd.crosstab(X[k].fillna('Missing'),df[target])[labels]
    counts[k]=[[str(i),*map(int,row)] for i,row in z.iterrows()]
models=[]
for j in range(3):
    enc=Pipeline([('fill',SimpleImputer(strategy='constant',fill_value='Missing')),
                  ('one',OneHotEncoder(handle_unknown='ignore'))])
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',enc,cat)])
    # Cấu hình đã được chọn bằng GridSearchCV trong notebook.
    cfg=dict(criterion='entropy',max_depth=8,min_samples_leaf=30) if j==2 else {}
    clf=DecisionTreeClassifier(**cfg,random_state=42,class_weight=dict(zip(labels,[1,4,20])) if j else None)
    start=time.perf_counter()
    clf.fit(prep.fit_transform(T),y)
    elapsed=time.perf_counter()-start
    points=clf.predict_proba(prep.transform(E))
    if j==2:
        points[:,list(clf.classes_).index(labels[2])]/=.55
    predicted=clf.classes_[points.argmax(axis=1)]
    cm=confusion_matrix(v,predicted,labels=labels)
    print('M',j+1,cm.tolist())
    cats=dict(zip(cat,[list(vals) for vals in prep.named_transformers_['cat']['one'].categories_]))
    features=[(k,None) for k in num]+[(k,x) for k in cat for x in cats[k]]
    tree=clf.tree_
    nodes=[]
    importance=dict.fromkeys(keys,0.)
    for i,f in enumerate(tree.feature):
        if f<0:
            nodes.append([float(tree.value[i,0,list(clf.classes_).index(l)]) for l in labels])
        else:
            k,x=features[f]
            importance[k]+=float(clf.feature_importances_[f])
            nodes.append([keys.index(k),x if x is not None else float(tree.threshold[i]),int(tree.children_left[i]),int(tree.children_right[i])])
    models.append(dict(nodes=nodes,cm=cm.tolist(),depth=tree.max_depth,leaves=int(clf.get_n_leaves()),
                       seconds=round(elapsed,4),imp=importance,expected=[labels.index(l) for l in predicted]))
data=dict(keys=keys,names=names,models=models,counts=counts,labels=labels,cats=cats,excluded=excluded,
          missing=df.isna().sum().to_dict(),rawMissing=raw.isna().sum().to_dict(),duplicates=int(raw.duplicated().sum()),
          sample=json.loads(E.fillna('Missing').to_json(orient='values')),actual=[labels.index(l) for l in v],
          train=y.value_counts()[labels].tolist(),test=v.value_counts()[labels].tolist(),width=len(features),
          med=T[num].median().to_dict())
payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
Path('Traffic_Safety.html').write_text(Path('dashboard.template.html').read_text(encoding='utf-8-sig').replace('/*PAYLOAD*/',payload),encoding='utf-8')

