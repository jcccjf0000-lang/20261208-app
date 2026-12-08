import streamlit as st
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
)

NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "survived"


@st.cache_data
def load_and_clean_data():
    """Load Seaborn's Titanic dataset and perform basic cleaning."""
    df = sns.load_dataset("titanic")

    # Keep the fields used by the model and remove rows without a target.
    df = df[FEATURES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])

    # Normalize values and mark impossible numeric values as missing.
    df["sex"] = df["sex"].astype("string").str.lower().str.strip()
    df["embarked"] = df["embarked"].astype("string").str.upper().str.strip()

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = pd.NA

    df[TARGET] = df[TARGET].astype(int)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    return model, accuracy, report


def main():
    st.title("🚢 Titanic 生存預測系統")
    st.caption("探索鐵達尼號乘客資料，並使用機器學習模型預測乘客的生存可能性。")

    try:
        data = load_and_clean_data()
    except Exception as exc:
        st.error(
            "無法載入 Seaborn Titanic 資料集。首次執行需要網路連線以取得資料。"
        )
        st.exception(exc)
        st.stop()

    model, accuracy, report = train_model(data)

    # Overview metrics
    total = len(data)
    survival_rate = data[TARGET].mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("清理後乘客筆數", f"{total:,}")
    c2.metric("整體存活率", f"{survival_rate:.1%}")
    c3.metric("測試集模型準確率", f"{accuracy:.1%}")

    st.divider()
    st.header("📊 乘客資料探索")

    chart1, chart2 = st.columns(2)
    with chart1:
        st.subheader("不同性別的生存率")
        by_sex = data.groupby("sex", observed=True)[TARGET].mean().mul(100)
        st.bar_chart(by_sex.rename("生存率（%）"))
    with chart2:
        st.subheader("不同艙等的生存率")
        by_class = data.groupby("pclass")[TARGET].mean().mul(100)
        by_class.index = ["一等艙", "二等艙", "三等艙"]
        st.bar_chart(by_class.rename("生存率（%）"))

    st.subheader("不同年齡層的生存率")
    age_data = data.dropna(subset=["age"]).copy()
    age_data["年齡層"] = pd.cut(
        age_data["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["兒童（0–12）", "青少年（13–18）", "青年（19–35）",
                "成人（36–60）", "年長者（60+）"],
        include_lowest=True,
    )
    age_rate = age_data.groupby("年齡層", observed=True)[TARGET].mean().mul(100)
    st.bar_chart(age_rate.rename("生存率（%）"))

    with st.expander("查看清理後資料與模型評估"):
        st.write("模型使用欄位：", ", ".join(FEATURES))
        st.dataframe(data.head(20), use_container_width=True)
        st.write(f"測試集準確率：**{accuracy:.1%}**")
        metrics_df = pd.DataFrame(report).transpose()
        st.dataframe(metrics_df.round(3), use_container_width=True)

    st.divider()
    st.header("🔮 輸入乘客資料，預測生存結果")
    st.write("請填寫以下資訊，再按下「開始預測」。")

    with st.form("prediction_form"):
        left, right = st.columns(2)
        with left:
            pclass = st.selectbox("乘客艙等", [1, 2, 3], format_func=lambda x: f"{x} 等艙")
            sex = st.selectbox("性別", ["female", "male"],
                               format_func=lambda x: "女性" if x == "female" else "男性")
            age = st.number_input("年齡", min_value=0.0, max_value=100.0,
                                  value=28.0, step=1.0)
            fare = st.number_input("票價（英鎊）", min_value=0.0,
                                   max_value=600.0, value=32.0, step=1.0)
        with right:
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0,
                                    max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0,
                                    max_value=10, value=0, step=1)
            embarked = st.selectbox(
                "登船港口",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton（S）",
                    "C": "Cherbourg（C）",
                    "Q": "Queenstown（Q）",
                }[x],
            )
        submitted = st.form_submit_button("🚀 開始預測", use_container_width=True)

    if submitted:
        passenger = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "fare": fare,
            "embarked": embarked,
        }])[FEATURES]

        prediction = int(model.predict(passenger)[0])
        probabilities = model.predict_proba(passenger)[0]
        survival_probability = float(probabilities[list(model.classes_).index(1)])

        st.subheader("預測結果")
        if prediction == 1:
            st.success("🎉 模型預測：這位乘客可能存活！")
        else:
            st.error("⚠️ 模型預測：這位乘客可能未能存活。")
        st.metric("模型估計存活機率", f"{survival_probability:.1%}")
        st.progress(survival_probability)

        st.caption(
            "提醒：這是使用歷史資料訓練的教學示範模型，預測結果僅供學習與展示，"
            "不代表真實個人的生存機率。"
        )


if __name__ == "__main__":
    main()
