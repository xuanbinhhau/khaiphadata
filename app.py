"""Chạy bằng python app.py hoặc python -m streamlit run app.py."""
from pathlib import Path
import os
import sys
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    os.chdir(Path(__file__).resolve().parent)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()),
                "--server.address=127.0.0.1", "--server.port=8502",
                "--browser.gatherUsageStats=false", *sys.argv[1:]]
    raise SystemExit(cli.main())

import altair as alt
import pandas as pd
import numpy as np
import rta_model as r

st.set_page_config(page_title="Traffic Safety · Cây quyết định", page_icon="🚗",
                   layout="wide", initial_sidebar_state="auto")

st.markdown("""<style>
[data-testid="stMainBlockContainer"] {max-width:1040px;padding:4.95rem 5rem 5rem}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3 {
    font-family:"Source Serif", Georgia,serif !important;line-height:1.2!important;
    letter-spacing:normal!important;color:#1f2328}
[data-testid="stMain"] h1 {font-size:2rem!important;font-weight:600!important}
[data-testid="stMain"] h3 {font-size:1.25rem!important;font-weight:500!important}
[data-testid="stMarkdownContainer"] p {line-height:1.6}
[data-testid="stMetricValue"] {font-size:2rem!important;font-weight:400!important}
[data-testid="stSidebar"] [role="radiogroup"] {gap:0}
[data-testid="stSidebar"] [role="radiogroup"] label {min-height:1.4rem}
[data-testid="stSidebar"] hr {margin:2rem 0}
[data-testid="stHeader"] {background:white}
[data-testid="stToolbarActions"],[data-testid="stMainMenu"] {display:none!important}
[data-testid="stMain"] [data-testid="stForm"] {border:none;padding:0}
.runinfo{border-left:2px solid #d5dbe1;padding:3px 0 3px 12px;line-height:1.6;
    font-family:"Source Code Pro",monospace;font-size:13px;color:#626b75;overflow-wrap:anywhere;margin-bottom:.35rem}
.heat{width:100%;border-collapse:collapse;text-align:center;font-size:14px}
.heat td{padding:10px 4px;border:3px solid white}
.heat strong{font-size:19px;display:block;font-weight:500}
.heat small{font-size:12px}
@media(max-width:1120px){[data-testid="stMainBlockContainer"]{padding:5rem 2rem 4rem}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]){display:grid!important;grid-template-columns:1fr 1fr}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stColumn"] {width:100%!important}}
@media(max-width:640px){[data-testid="stMainBlockContainer"]{padding:4rem 1rem 3rem}
[data-testid="stMain"] h1{font-size:1.65rem!important}
.heat td{font-size:12px;padding:6px 1px}}
.case-compare {container-type:inline-size}
.case-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.case-grid.manual {grid-template-columns:repeat(3,minmax(0,1fr))}
.case-cell {padding:12px 10px;border-radius:6px;background:#f6f8fa}
.case-cell.truth {background:#e9eff5}
.case-cell small {display:block;font-size:14px;color:#465462}
.case-cell strong {display:block;font-size:17px;margin:4px 0}
.case-cell span {font-size:13px;font-weight:600}
.case-cell .yes {color:#136441}
.case-cell .no {color:#9a3030}
@container (max-width:545px){.case-grid:not(.manual){grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (max-width:405px){.case-grid.manual{grid-template-columns:1fr}}
</style>""",unsafe_allow_html=True)

PAGES = ["Tổng quan", "Phân tích dữ liệu", "Tiền xử lý dữ liệu", "Đánh giá mô hình",
         "Dự đoán tai nạn", "Dự đoán hàng loạt"]
HEADINGS = ["Ứng dụng thuật toán cây quyết định trong phân loại mức độ nghiêm trọng của tai nạn giao thông",
            "Phân tích dữ liệu tai nạn giao thông","Dữ liệu và tiền xử lý",
            "Thực nghiệm · So sánh ba cây quyết định",
            "Phân loại một hồ sơ tai nạn","Phân loại hàng loạt từ tệp CSV"]
COLORS = ["#526e8c","#ae7139","#973333"]
BLUE = ["#526e8c","#ae7139","#973333"]
FMT = lambda x: f"{x:,.0f}".replace(",",".")
PCT = lambda x: f"{x:.2%}".replace(".",",")

def runinfo(*lines):
    st.markdown('<div class="runinfo">'+'<br>'.join(lines)+'</div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**Cây quyết định · tai nạn giao thông**")
    st.caption("Thực nghiệm khai phá dữ liệu")
    page = PAGES.index(st.radio("Mục", PAGES, label_visibility="collapsed", key="navigation"))
    st.divider()
    st.markdown("**Cấu hình chạy**")
    model_key = st.selectbox("Mô hình",list(r.TITLES),index=2,
                             format_func=lambda k:f"{k} · {r.TITLES[k]}",key="model")
    if model_key == "M3" and page == 3:
        ratio = st.slider("Ngưỡng mô phỏng",.20,1.,r.RATIO,.05,
                          help="Chỉ thay đổi phần mô phỏng. Dự đoán chính thức dùng 0,55.")
    runinfo("criterion = "+("entropy" if model_key=="M3" else "gini"),
            "random_state = 42", "đặc trưng = 23",
            "trọng số = "+("1 : 1 : 1" if model_key=="M1" else "1 : 4 : 20"),
            *(["ngưỡng = 0,55"] if model_key=="M3" else []))

st.title(HEADINGS[page], anchor=False)

@st.cache_resource(show_spinner="Đang đọc rta.csv và huấn luyện ba cây quyết định…")
def load(csv_stamp, code_stamp):
    return r.train()

d = load(r.CSV.stat().st_mtime_ns,Path(r.__file__).stat().st_mtime_ns)

def cards(items):
    for col,(title,value) in zip(st.columns(len(items)),items):
        col.metric(title,value)

def show(frame, **opts):
    st.dataframe(frame,hide_index=True,width="stretch",**opts)

def severity_chart(frame, field):
    summary = frame.melt(id_vars=field,var_name="Mức độ",value_name="Số vụ")
    chart = alt.Chart(summary).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Số vụ:Q"),y=alt.Y(field+":N",sort=frame[field].tolist(),axis=alt.Axis(labelLimit=265)),
        color=alt.Color("Mức độ:N",scale=alt.Scale(domain=r.VI,range=COLORS),legend=alt.Legend(orient="top")),
        tooltip=[field,"Mức độ","Số vụ"])
    st.altair_chart(chart.properties(height=max(160,len(frame)*30)),width="stretch")

def data_dictionary():
    st.subheader("Thông tin các cột dữ liệu")
    st.write("Tệp `rta.csv` có **32 cột gốc**, gồm 31 cột mô tả và nhãn `Accident_severity`. "
             "Bảng dưới đây có thêm dòng `Hour` để giải thích cách chuyển đổi `Time` thành giờ nguyên.")
    rows = []
    for i, field in enumerate([*d.raw.columns, "Hour"], 1):
        series = d.df[field] if field == "Hour" else d.raw[field]
        if field == "Time":
            role, kind = "Tách thành Hour", "Thời gian"
        elif field == "Hour":
            role, kind = "Đầu vào · tạo từ Time", "Số nguyên"
        else:
            role = "Nhãn mục tiêu" if field == r.TARGET else "Loại" if field in r.EXCLUDE else "Đầu vào"
            kind = "Số nguyên" if field in r.NUM or field == "Number_of_casualties" else "Phân loại"
        example = series.dropna()
        if kind == "Phân loại":
            example = example[~example.astype(str).str.strip().str.lower().isin(["na","unknown","?",""])]
        value = str(int(example.iloc[0])) if kind == "Số nguyên" else str(example.iloc[0])
        rows.append([i,field,d.names[field],kind,role,value])
    table = pd.DataFrame(rows, columns=["STT","Tên cột","Ý nghĩa","Kiểu dữ liệu","Vai trò","Ví dụ"])
    show(table, height=390, column_config={"STT":st.column_config.NumberColumn(width=50)})
    st.caption("Mô hình dùng 22 cột gốc và Hour, tổng cộng 23 thuộc tính. Ví dụ, 17:02:00 được chuyển thành 17. Tám cột bị loại và nhãn mục tiêu không tham gia dự đoán.")


def overview():
    counts = d.df[r.TARGET].value_counts()[r.LABELS]
    cm = d.models[model_key].cm
    mt = r.metrics(cm)
    st.caption("Dữ liệu: Road Traffic Accidents ([Kaggle](https://www.kaggle.com/competitions/road-traffic-accidents)) · Python, pandas, scikit-learn")
    st.write(f"Đề tài sử dụng cây quyết định CART để phân loại {FMT(len(d.raw))} hồ sơ tai nạn thành ba mức độ: thương nhẹ, thương nặng và tử vong. "
             f"Trên {FMT(len(d.v))} hồ sơ kiểm tra, {model_key} nhận diện đúng {FMT(cm[0,0])} trong {FMT(cm[0].sum())} vụ thương nhẹ, {cm[1,1]} trong {cm[1].sum()} vụ thương nặng và {cm[2,2]} trong {cm[2].sum()} vụ tử vong.")
    runinfo(f"dữ liệu {FMT(len(d.df))} hồ sơ · 32 cột → 23 thuộc tính · 161 biến sau mã hóa",
            f"huấn luyện {FMT(len(d.tr))} · kiểm tra {FMT(len(d.te))} · phân tầng 80/20",
            f"{model_key} · độ sâu {d.models[model_key].clf.get_depth()} · {FMT(d.models[model_key].clf.get_n_leaves())} lá")
    for col,(name,val,note) in zip(st.columns(5),[
            ("Số hồ sơ",FMT(len(d.df)),"sau làm sạch"),("Accuracy",PCT(mt["Accuracy"]),model_key+" · tập kiểm tra"),
            ("Recall thương nhẹ",PCT(cm[0,0]/cm[0].sum()),f"{FMT(cm[0,0])}/{FMT(cm[0].sum())} vụ"),
            ("Recall thương nặng",PCT(cm[1,1]/cm[1].sum()),f"{cm[1,1]}/{cm[1].sum()} vụ"),
            ("Recall tử vong",PCT(mt["Fatal_recall"]),f"{cm[2,2]}/{cm[2].sum()} vụ")]):
        col.metric(name,val,delta=note,delta_color="off",delta_arrow="off")
    data_dictionary()
    with st.container(border=False):
        st.subheader("Phân bố mức độ nghiêm trọng")
        for k,n,c in zip(r.VI,counts,COLORS):
            st.markdown(f'<b>{k} · {FMT(n)} vụ</b> &nbsp; {PCT(n/counts.sum())}<div style="background:#f1f3f5;border-radius:5px;margin:6px 0 9px"><div style="width:{100*n/counts.sum()}%;height:14px;background:{c};border-radius:5px"></div></div>',unsafe_allow_html=True)
        st.caption("Vụ thương nhẹ chiếm phần lớn dữ liệu. Để hiểu khả năng phát hiện các vụ nghiêm trọng, cần xem thêm recall và precision từng lớp.")
    st.subheader("Quy trình thực nghiệm")
    st.markdown("**01 · Dữ liệu**　Đọc hồ sơ RTA, kiểm tra giá trị thiếu và phân bố nhãn.\n\n"
                "**02 · Tiền xử lý**　Tách giờ, chọn 23 thuộc tính và chia phân tầng 80/20.\n\n"
                "**03 · Mô hình**　Huấn luyện CART mặc định, CART có trọng số và cây tối ưu.\n\n"
                "**04 · Đánh giá**　Đối chiếu từng dự đoán với nhãn thật trên cùng tập kiểm tra.")
    st.caption("Ứng dụng phục vụ học tập và phân loại hồi cứu. Không dùng để điều phối cứu hộ hay đánh giá thương tích.")
    with st.expander("Xem dữ liệu gốc"):
        show(d.raw.head(100))

def explore():
    st.write("Chọn một thuộc tính để so sánh số vụ và tỷ lệ thương nhẹ, thương nặng, tử vong giữa các nhóm.")
    field = st.selectbox("Thuộc tính phân tích",["Hour"]+[k for k in d.x if k!="Hour"],format_func=d.names.get)
    x = d.x[field].fillna("Missing")
    counts = pd.crosstab(x,d.df[r.TARGET])[r.LABELS]
    counts.columns = r.VI
    counts.index = counts.index.map(lambda v: str(int(v)) if field in r.NUM else str(v))
    counts.index.name = d.names[field]
    with st.container(border=False):
        st.subheader("Số vụ theo nhóm")
        severity_chart(counts.reset_index(),d.names[field])
    counts["Tổng"] = counts.sum(axis=1)
    for severity in r.VI:
        counts["Tỷ lệ " + severity.lower()] = (counts[severity] / counts["Tổng"]).map(PCT)
    show(counts.reset_index())
    st.caption("Mỗi tỷ lệ được tính trên tổng số vụ cùng hàng. Do làm tròn đến hai chữ số thập phân, tổng ba tỷ lệ có thể lệch 0,01 điểm phần trăm so với 100%.")

def preprocess():
    cards([("Tập huấn luyện",FMT(len(d.tr))),("Tập kiểm tra",FMT(len(d.te))),("Sau mã hóa",len(d.models["M3"].features)),("Dòng trùng",int(d.raw.duplicated().sum()))])
    st.subheader("1 · Làm sạch và chọn thuộc tính")
    st.write("Chuẩn hóa khoảng trắng, chuyển na, Unknown và ? thành giá trị thiếu. Tách giờ nguyên từ Time. Loại 8 biến về nạn nhân, thương vong và nguyên nhân để hạn chế rò rỉ nhãn và sử dụng thông tin hiện trường.")
    rows = []
    for k in d.raw:
        field = "Hour" if k=="Time" else k
        role = "Loại" if k in r.EXCLUDE else "Nhãn" if k==r.TARGET else "Tách giờ" if k=="Time" else "Số" if k in r.NUM else "One-hot"
        rows.append([k,d.names[k],d.raw[k].isna().sum(),d.df[field].isna().sum(),role])
    show(pd.DataFrame(rows,columns=["Cột gốc","Ý nghĩa","Trống ban đầu","Thiếu sau chuẩn hóa","Xử lý"]),height=350)
    st.subheader("2 · Chia phân tầng và mã hóa")
    st.write("Giữ tỷ lệ từng lớp với random_state = 42. Chỉ học phép biến đổi trên tập huấn luyện. Hai cột số dùng trung vị, 21 cột phân loại dùng nhóm Missing và One-Hot Encoding.")
    show(pd.DataFrame({"Lớp":r.VI,"Huấn luyện":d.y.value_counts()[r.LABELS].values,
        "Kiểm tra":d.v.value_counts()[r.LABELS].values,"Trọng số M1":[1]*3,"Trọng số M2, M3":list(r.WEIGHTS.values())}))
    with st.expander("Xem 10 dòng sau mã hóa"):
        b=d.models["M3"]
        show(pd.DataFrame(b.prep.transform(d.tr.head(10)).toarray(),columns=b.prep.get_feature_names_out()))
def heat(cm):
    html = '<table class="heat"><tr><td>Thực tế ↓ / Dự đoán →</td>'+''.join(f"<td>{v}</td>" for v in r.VI)+'</tr>'
    for i,row in enumerate(cm):
        html += f"<tr><td>{r.VI[i]}</td>"
        for j,count in enumerate(row):
            bg = "#d4e0ec" if i==j else "#f6f8fa"
            html += f'<td style="background:{bg};color:#162d4a"><strong>{FMT(count)}</strong><small>{PCT(count/row.sum())}</small></td>'
        html += "</tr>"
    st.markdown(html+"</table>",unsafe_allow_html=True)

def evaluate():
    st.write("Ba mô hình dùng chung tập kiểm tra. M1 là cây mặc định, M2 thêm trọng số lớp và M3 điều chỉnh tham số cùng ngưỡng dự đoán tử vong.")
    runinfo("CART · 9.852 mẫu huấn luyện · 2.464 mẫu kiểm tra", "M3 · GridSearchCV · 96 cấu hình × 5 phần · ngưỡng 0,55")
    st.subheader("Bảng so sánh ba mô hình")
    rows = [{"Model":k,**r.metrics(b.cm),"Time_seconds":b.seconds} for k,b in d.models.items()]
    tab = pd.DataFrame(rows)
    show(tab,column_config={c:st.column_config.NumberColumn(format="%.4f") for c in tab.columns[1:]},row_height=40)
    st.caption("Thời gian tính bằng giây cho một lần fit, gồm cả tiền xử lý. M3 dùng cấu hình đã chọn trong notebook, không tính thời gian tìm kiếm.")
    k = model_key
    b = d.models[k]
    metrics = r.metrics(b.cm)
    st.subheader(f"{k} · {r.TITLES[k]}")
    cards([(name.replace("_"," ").title(),PCT(v)) for name,v in list(metrics.items())[:4]])
    with st.container(border=False):
        st.subheader("Biểu đồ so sánh mô hình")
        plot = tab.drop(columns="Time_seconds").melt(id_vars="Model",var_name="Chỉ số",value_name="Điểm")
        plot["Chỉ số"] = plot["Chỉ số"].str.replace("_"," ")
        chart = alt.Chart(plot).mark_bar(cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
            x=alt.X("Chỉ số:N",sort=[s.replace("_"," ") for s in metrics],axis=alt.Axis(labelAngle=-20),title=None),
            xOffset="Model:N",y=alt.Y("Điểm:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%")),
            color=alt.Color("Model:N",scale=alt.Scale(range=BLUE),legend=alt.Legend(orient="top",title=None)),
            tooltip=["Model","Chỉ số",alt.Tooltip("Điểm:Q",format=".2%")])
        st.altair_chart(chart.properties(height=280),width="stretch")
    st.subheader("Ma trận nhầm lẫn · "+k)
    heat(b.cm)
    st.caption("Ô xanh lá là dự đoán đúng. Tỷ lệ tính trên từng hàng. Recall macro bằng balanced accuracy trong bài toán này.")
    show(r.report(b.cm).round(4))
    st.write(f"{k} nhận diện đúng {b.cm[2,2]}/{b.cm[2].sum()} vụ tử vong và báo nhầm {b.cm[:2,2].sum()} vụ. Precision của lớp tử vong là {PCT(b.cm[2,2]/max(1,b.cm[:,2].sum()))}.")
    if k=="M3":
        with st.container(border=False):
            st.subheader("Mô phỏng ngưỡng tử vong")
            st.write("Cây dùng entropy, độ sâu tối đa 8, ít nhất 30 mẫu mỗi lá và trọng số 1 : 4 : 20. Notebook chọn tham số qua 96 cấu hình và 5 phần kiểm định, ưu tiên F2 của hai lớp hiếm.")
            runinfo(f"ngưỡng mô phỏng = {ratio:.2f} · điều chỉnh ở thanh bên")
            cm = r.matrix(d.v,r.decide(b.scores,ratio))
            cards([("Accuracy",PCT(r.metrics(cm)["Accuracy"])),("Đúng thương nặng",f"{cm[1,1]}/{cm[1].sum()}"),
                   ("Đúng tử vong",f"{cm[2,2]}/{cm[2].sum()}"),("Báo nhầm tử vong",str(cm[:2,2].sum()))])
            st.caption("M3 chọn tử vong nếu điểm lớp này đạt ít nhất ngưỡng nhân với điểm cao hơn của hai lớp còn lại. Thanh trượt chỉ thay đổi mô phỏng. Các phần khác giữ ngưỡng 0,55.")
            st.caption("Ngưỡng được chọn sau khi đã xem tập kiểm tra. Cần dữ liệu độc lập để đánh giá khả năng áp dụng.")
    st.subheader("Mức độ quan trọng của thuộc tính")
    imp = b.importance.nlargest(10).rename(index=d.names).rename_axis("Thuộc tính").reset_index(name="Tỷ trọng")
    st.altair_chart(alt.Chart(imp).mark_bar(color="#526e8c",cornerRadiusEnd=4).encode(
        x=alt.X("Tỷ trọng:Q",axis=alt.Axis(format=".0%")),y=alt.Y("Thuộc tính:N",sort="-x",axis=alt.Axis(labelLimit=250)),
        tooltip=["Thuộc tính",alt.Tooltip("Tỷ trọng:Q",format=".2%")]).properties(height=320),width="stretch")
    st.caption("Tổng độ giảm hỗn tạp đã chuẩn hóa theo cột gốc. Chỉ số này không thể hiện quan hệ nhân quả.")
    with st.expander("Sơ đồ ba tầng đầu của cây · "+k):
        tree = b.clf.tree_
        nodes = []
        def visit(i,depth):
            f = tree.feature[i]
            if f<0:
                text = dict(zip(r.LABELS,r.VI))[b.clf.classes_[tree.value[i,0].argmax()]]
            else:
                field,val=b.features[f]
                text=d.names[field]+(" ≠ "+str(val) if val is not None else f" ≤ {tree.threshold[i]:g}")
            text=text.replace('"',"'")
            nodes.append(f'n{i} [label="{text}\\n{tree.n_node_samples[i]} mẫu"]')
            if depth<2 and f>=0:
                for child,side in [(tree.children_left[i],"Đúng"),(tree.children_right[i],"Sai")]:
                    nodes.append(f'n{i} -> n{child} [label="{side}"]')
                    visit(child,depth+1)
        visit(0,0)
        st.graphviz_chart('digraph {node [shape=box style="rounded,filled" fillcolor="#f2f5f8" color="#8b9aaa"];'+';'.join(nodes)+'}',width="stretch")
        st.caption(f"Cây có độ sâu {b.clf.get_depth()} và {FMT(b.clf.get_n_leaves())} lá. Để xem đường đi đầy đủ, chọn Dự đoán tai nạn.")

def compare_severity(predictions, actual=None):
    labels = dict(zip(r.LABELS, r.VI))
    cells = []
    if actual is not None:
        cells.append(f'<div class="case-cell truth"><small>Mức độ thực tế</small>'
                     f'<strong>{labels[actual]}</strong><span>Hồ sơ gốc</span></div>')
    for key in ("M1", "M2", "M3"):
        predicted = predictions[key]
        badge = ""
        if actual is not None:
            badge = ('<span class="yes">✓ Đúng</span>' if predicted == actual
                     else '<span class="no">✗ Sai</span>')
        cells.append(f'<div class="case-cell"><small>Dự đoán {key}</small>'
                     f'<strong>{labels[predicted]}</strong>{badge}</div>')
    layout = "case-grid manual" if actual is None else "case-grid"
    st.markdown(f'<div class="case-compare"><div class="{layout}">'
                + "".join(cells) + "</div></div>", unsafe_allow_html=True)


def single():
    k = model_key
    b = d.models[k]
    mode = st.radio("Phương thức nhập dữ liệu",
                    ["Chọn mẫu từ tập kiểm tra", "Tự nhập thông tin"],
                    horizontal=True, key="prediction_mode")
    actual = None
    if mode == "Chọn mẫu từ tập kiểm tra":
        demo = d.models["M3"]
        changed = (d.v == r.LABELS[2]) & (demo.pred == r.LABELS[2]) & (r.decide(demo.scores) != demo.pred)
        options = list(range(len(d.te)))
        example = int(np.flatnonzero(changed)[0]) if changed.any() else None
        if example is not None:
            options.remove(example)
            options.insert(0, example)

        def title(i):
            suffix = " · Ví dụ đổi nhãn ở M3" if i == example else ""
            return f"Hồ sơ kiểm tra #{i+1}{suffix}"

        idx = st.selectbox("Chọn hồ sơ", options, format_func=title, key="test_record")
        x = d.te.iloc[[idx]]
        values = x.iloc[0].fillna("Missing").to_dict()
        actual = d.v.iloc[idx]
        predictions = {key: model.pred.loc[x.index[0]] for key, model in d.models.items()}
        with st.container(border=True):
            compare_severity(predictions, actual)
            with st.expander("Xem 23 thuộc tính của hồ sơ"):
                st.caption("Mức độ thực tế chỉ dùng để đối chiếu, không thuộc 23 biến đầu vào.")
                show(pd.DataFrame([{"Thuộc tính":d.names[f],
                                    "Giá trị":str(int(v)) if f in r.NUM else str(v)}
                                   for f,v in values.items()]), height=410)
    else:
        st.caption("Biểu mẫu độc lập. Giá trị gợi ý là trung vị cho cột số và nhóm phổ biến nhất cho cột phân loại trong tập huấn luyện. Bạn có thể thay đổi cả 23 trường.")
        values = {}
        groups = [
            ("Thời gian và hiện trường", ["Hour","Day_of_week","Area_accident_occured",
             "Light_conditions","Weather_conditions","Lanes_or_Medians","Road_allignment",
             "Types_of_Junction","Road_surface_type","Road_surface_conditions"]),
            ("Phương tiện và va chạm", ["Number_of_vehicles_involved","Type_of_vehicle",
             "Owner_of_vehicle","Service_year_of_vehicle","Defect_of_vehicle",
             "Type_of_collision","Vehicle_movement","Pedestrian_movement"]),
            ("Người lái xe", ["Age_band_of_driver","Sex_of_driver","Educational_level",
             "Vehicle_driver_relation","Driving_experience"])
        ]
        if st.button("Khôi phục giá trị gợi ý", key="reset_manual"):
            for field in d.x:
                st.session_state.pop("manual_"+field, None)
        for heading,fields in groups:
            st.subheader(heading)
            cols = st.columns(3)
            for n,field in enumerate(fields):
                col = cols[n%3]
                key = "manual_"+field
                if field in r.NUM:
                    lo,hi = (0,23) if field=="Hour" else (1,7)
                    values[field] = col.number_input(d.names[field],lo,hi,
                        int(d.tr[field].median()),key=key,help=field)
                else:
                    opts = list(b.cats[field])
                    default = d.tr[field].mode().iat[0]
                    values[field] = col.selectbox(d.names[field],opts,
                        index=opts.index(default),key=key,help=field)
        x = pd.DataFrame([values],columns=d.x.columns)
    st.caption("Chọn mô hình ở thanh bên để xem điểm phân lớp và đường đi trong cây. Bảng so sánh luôn hiển thị cả ba mô hình.")
    action = f"Xem điểm và đường đi của {k}" if actual is not None else "Dự đoán với cả 3 mô hình"
    if st.button(action,type="primary",width="stretch", key="predict_case"):
        scores=r.score(b,x)
        if actual is None:
            predictions = {}
            for key, model in d.models.items():
                points = scores if key == k else r.score(model, x)
                predictions[key] = r.decide(points, model.ratio).iloc[0]
            compare_severity(predictions)
        st.subheader("Điểm phân lớp · "+k)
        cards([(l,PCT(scores[t].iloc[0])) for t,l in zip(r.LABELS,r.VI)])
        st.caption("Điểm tại lá có tính trọng số của mô hình, không phải xác suất thương vong đã hiệu chuẩn.")
        if k=="M3":
            fatal=scores[r.LABELS[2]].iloc[0]
            best=scores[r.LABELS[:2]].iloc[0].max()
            st.write(f"Điểm tử vong {fatal:.4f} {'≥' if fatal>=r.RATIO*best else '<'} 0,55 × {best:.4f}. Nhãn trước ngưỡng là {r.VI[r.LABELS.index(r.decide(scores).iloc[0])]}.")
        st.subheader("Đường đi từ gốc đến lá")
        row=b.prep.transform(x)
        tree=b.clf.tree_
        path=[]
        for node in b.clf.decision_path(row).indices:
            f=tree.feature[node]
            if f<0:
                continue
            field,val=b.features[f]
            left=row[0,f]<=tree.threshold[node]
            rule=("≤ " if left else "> ")+str(tree.threshold[node]) if val is None else ("khác " if left else "là ")+str(val)
            path.append([int(node),d.names[field],str(values[field]),rule,"Trái" if left else "Phải"])
        show(pd.DataFrame(path,columns=["Nút","Thuộc tính","Giá trị","Điều kiện thỏa mãn","Nhánh"]))

def bulk():
    key=model_key
    st.write("Tải lên rta.csv gốc hoặc CSV UTF-8 gồm 23 cột theo mẫu. Có thể dùng Time dạng HH:MM:SS thay cho Hour.")
    st.download_button("Tải mẫu 10 hồ sơ",d.te.head(10).to_csv(index=False).encode("utf-8-sig"),"Mau_RTA.csv","text/csv")
    upload=st.file_uploader("Chọn tệp CSV",type=["csv"],max_upload_size=15)
    if upload is None:
        return
    from io import BytesIO
    try:
        frame=pd.read_csv(BytesIO(upload.getvalue()),encoding="utf-8-sig")
        result,unknown,missing=r.batch(d,frame,key)
    except (ValueError, UnicodeError, pd.errors.ParserError) as err:
        st.error(str(err))
        return
    cards([("Hồ sơ",FMT(len(result)))]+[(t,FMT((result.Du_doan==t).sum())) for t in r.VI])
    st.caption(f"Đã xử lý {FMT(missing)} ô thiếu. Có {FMT(unknown)} giá trị ngoài danh mục huấn luyện, được mã hóa bằng 0 cho nhóm tương ứng.")
    show(result[["Du_doan"]+["Score_"+k for k in r.LABELS]].head(100))
    export=result.copy()
    for col in export.select_dtypes(include=["object","string"]):
        export[col]=export[col].str.replace(r"^(?=\s*[=+@-])","'",regex=True)
    export.columns=[("'"+c) if c.lstrip().startswith(("=","+","-","@")) else c for c in export.columns]
    st.download_button("Tải kết quả CSV",export.to_csv(index=False).encode("utf-8-sig"),
                       f"Du_doan_{key}.csv","text/csv",type="primary")

[overview,explore,preprocess,evaluate,single,bulk][page]()
