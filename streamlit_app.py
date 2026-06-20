from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from config import (
    APP_COMPARISON_FEATURES,
    FEATURE_LABELS,
    FEATURE_PATH,
    FIGURE_DIR,
    REPORT_DIR,
)
from utils.chart_utils import feature_boxplot, feature_mean_bar
from utils.data_loader import load_feature_table, load_json
from utils.image_features import extract_visual_features


st.set_page_config(
    page_title="专辑封面视觉特征分析系统",
    page_icon="◼",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #1f2529;
            --muted: #667078;
            --line: #d9dee2;
            --soft: #f4f6f7;
            --blue: #2f6b9a;
            --red: #b64d45;
        }
        .stApp {
            background: #ffffff;
            color: var(--ink);
        }
        .block-container {
            max-width: 1280px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3, p, div, label {
            font-family: "Microsoft YaHei", "Arial", sans-serif;
            letter-spacing: 0;
        }
        h1 {
            font-size: 2rem !important;
            line-height: 1.25 !important;
        }
        h2 {
            font-size: 1.35rem !important;
            margin-top: 1.2rem !important;
        }
        h3 {
            font-size: 1.05rem !important;
        }
        [data-testid="stMetric"] {
            border-top: 3px solid var(--blue);
            border-bottom: 1px solid var(--line);
            padding: 12px 4px 10px 4px;
            background: transparent;
        }
        [data-testid="stMetricLabel"] {
            color: var(--muted);
        }
        div[data-testid="stSidebar"] {
            border-right: 1px solid var(--line);
            background: var(--soft);
        }
        .method-note {
            border-left: 4px solid var(--blue);
            padding: 10px 14px;
            background: var(--soft);
            color: var(--ink);
            margin: 8px 0 18px;
        }
        .warning-note {
            border-left: 4px solid var(--red);
            padding: 10px 14px;
            background: #fbf4f3;
            color: var(--ink);
            margin: 8px 0 18px;
        }
        .section-label {
            color: var(--muted);
            font-size: .82rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: .25rem;
        }
        .stButton button, .stDownloadButton button {
            border-radius: 4px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict, dict]:
    features = load_feature_table(FEATURE_PATH)
    data_summary = load_json(REPORT_DIR / "data_check_summary.json")
    model_summary = load_json(REPORT_DIR / "model_training_summary.json")
    return features, data_summary, model_summary


def page_header(title: str, description: str) -> None:
    st.markdown('<div class="section-label">Album Cover Visual Analytics</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def image_if_exists(path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"尚未找到图像文件：{path.name}")


def visual_similarity(
    uploaded_features: dict[str, float],
    feature_table: pd.DataFrame,
) -> pd.DataFrame:
    feature_names = APP_COMPARISON_FEATURES
    centroids = feature_table.groupby("genre")[feature_names].mean()
    means = feature_table[feature_names].mean()
    standard_deviations = feature_table[feature_names].std().replace(0, 1)

    uploaded = pd.Series(uploaded_features)[feature_names]
    normalized_centroids = (centroids - means) / standard_deviations
    normalized_uploaded = (uploaded - means) / standard_deviations
    distances = np.sqrt(((normalized_centroids - normalized_uploaded) ** 2).mean(axis=1))

    result = distances.sort_values().rename("distance").reset_index()
    maximum = max(float(result["distance"].max()), 1e-9)
    result["similarity"] = (1 - result["distance"] / maximum).clip(0, 1)
    return result


def percentile_scores(
    uploaded_features: dict[str, float],
    feature_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for feature in APP_COMPARISON_FEATURES:
        value = float(uploaded_features[feature])
        percentile = float((feature_table[feature] <= value).mean() * 100)
        rows.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "value": value,
                "percentile": percentile,
            }
        )
    return pd.DataFrame(rows)


def render_overview(features: pd.DataFrame, data_summary: dict, model_summary: dict) -> None:
    page_header(
        "专辑封面视觉特征分析系统",
        "从 parquet 图像数据读取到视觉特征表、探索性分析和基础分类验证的完整数据工程流程。",
    )

    metric_columns = st.columns(5)
    values = [
        ("原始封面", f"{data_summary['num_rows']:,}"),
        ("音乐风格", str(len(data_summary["label_names"]))),
        ("建模样本", f"{len(features):,}"),
        ("视觉特征", str(len(model_summary["feature_columns"]))),
        ("坏图", str(data_summary["bad_image_count"])),
    ]
    for column, (label, value) in zip(metric_columns, values):
        column.metric(label, value)

    st.markdown(
        """
        <div class="method-note">
        <strong>项目定位：</strong>系统重点是将非结构化专辑封面转换为结构化视觉特征，
        并分析视觉表达与音乐风格标签之间的关联。模型结果仅作为基础验证。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("数据工程流程")
    flow_columns = st.columns(7)
    flow_items = [
        ("01", "parquet 读取"),
        ("02", "图像检查"),
        ("03", "特征提取"),
        ("04", "特征表"),
        ("05", "EDA"),
        ("06", "Baseline"),
        ("07", "结果输出"),
    ]
    for column, (number, label) in zip(flow_columns, flow_items):
        column.markdown(f"**{number}**  \n{label}")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("类别分布")
        label_counts = pd.DataFrame(
            {
                "genre": list(data_summary["label_counts"].keys()),
                "count": list(data_summary["label_counts"].values()),
            }
        )
        figure = px.bar(
            label_counts,
            x="genre",
            y="count",
            labels={"genre": "音乐风格", "count": "样本数量"},
            color_discrete_sequence=["#2f6b9a"],
        )
        figure.update_layout(margin=dict(l=20, r=10, t=10, b=20))
        st.plotly_chart(figure, use_container_width=True)
    with right:
        st.subheader("Baseline 结果")
        model_metrics = pd.DataFrame(
            [
                {
                    "模型": "Logistic Regression",
                    "Accuracy": model_summary["metrics"]["logistic_regression"]["accuracy"],
                    "Macro F1": model_summary["metrics"]["logistic_regression"]["macro_f1"],
                },
                {
                    "模型": "Random Forest",
                    "Accuracy": model_summary["metrics"]["random_forest"]["accuracy"],
                    "Macro F1": model_summary["metrics"]["random_forest"]["macro_f1"],
                },
            ]
        )
        st.dataframe(
            model_metrics.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )
        st.markdown(
            """
            <div class="warning-note">
            20 类随机猜测基线约为 0.05。当前模型高于随机水平，但总体区分能力有限，
            说明颜色、亮度与边缘等低层特征不能完整表达封面语义。
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_data_explorer(features: pd.DataFrame, data_summary: dict) -> None:
    page_header(
        "数据探索",
        "检查数据规模、类别结构、样本图像和结构化特征记录。",
    )

    tab_distribution, tab_samples, tab_table = st.tabs(["类别结构", "封面样本", "特征表"])

    with tab_distribution:
        label_counts = pd.DataFrame(
            {
                "genre": list(data_summary["label_counts"].keys()),
                "count": list(data_summary["label_counts"].values()),
            }
        )
        figure = px.bar(
            label_counts,
            x="genre",
            y="count",
            color="count",
            color_continuous_scale=["#dceaf7", "#2f6b9a"],
            labels={"genre": "音乐风格", "count": "原始样本数量"},
        )
        figure.update_layout(coloraxis_showscale=False)
        st.plotly_chart(figure, use_container_width=True)
        st.write(
            "20 个类别均为 1000 张图像。全量检查的 20000 张图像均为 300×300 像素，坏图数量为 0。"
        )

    with tab_samples:
        image_if_exists(
            FIGURE_DIR / "album_cover_samples.png",
            "20 个音乐风格的专辑封面样本",
        )

    with tab_table:
        selected_genres = st.multiselect(
            "筛选音乐风格",
            sorted(features["genre"].unique()),
            default=[],
            placeholder="不选择表示显示全部类别",
        )
        filtered = features
        if selected_genres:
            filtered = filtered[filtered["genre"].isin(selected_genres)]
        st.dataframe(filtered.head(300), use_container_width=True, height=480)
        st.download_button(
            "下载当前筛选特征表",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="album_cover_features_filtered.csv",
            mime="text/csv",
        )


def render_feature_comparison(features: pd.DataFrame) -> None:
    page_header(
        "风格视觉特征对比",
        "选择音乐风格和视觉特征，通过分布与均值两个层面观察差异。",
    )

    control_a, control_b = st.columns([1, 2])
    with control_a:
        selected_feature = st.selectbox(
            "视觉特征",
            APP_COMPARISON_FEATURES,
            format_func=lambda name: FEATURE_LABELS[name],
        )
    with control_b:
        selected_genres = st.multiselect(
            "音乐风格",
            sorted(features["genre"].unique()),
            default=sorted(features["genre"].unique()),
        )

    if not selected_genres:
        st.warning("请至少选择一个音乐风格。")
        return

    box_tab, mean_tab, ranking_tab = st.tabs(["分布箱线图", "均值对比", "数据排名"])
    label = FEATURE_LABELS[selected_feature]

    with box_tab:
        st.plotly_chart(
            feature_boxplot(features, selected_feature, label, selected_genres),
            use_container_width=True,
        )
        st.caption("箱体重叠越明显，说明该单一特征越难独立区分类别。")

    with mean_tab:
        st.plotly_chart(
            feature_mean_bar(features, selected_feature, label, selected_genres),
            use_container_width=True,
        )

    with ranking_tab:
        ranking = (
            features[features["genre"].isin(selected_genres)]
            .groupby("genre")[selected_feature]
            .agg(["mean", "std", "min", "max"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        ranking.columns = ["音乐风格", "均值", "标准差", "最小值", "最大值"]
        st.dataframe(
            ranking.style.format(
                {"均值": "{:.4f}", "标准差": "{:.4f}", "最小值": "{:.4f}", "最大值": "{:.4f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )


def render_upload_analysis(features: pd.DataFrame) -> None:
    page_header(
        "上传封面视觉分析",
        "提取上传图片的低层视觉特征，并与数据集中 20 类封面的统计分布进行比较。",
    )

    st.markdown(
        """
        <div class="warning-note">
        本页输出的是<strong>视觉特征相似度</strong>，不是音乐风格识别结果。
        相似度只基于亮度、饱和度、对比度、色彩丰富度、明暗比例和边缘密度。
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("上传 JPG 或 PNG 专辑封面", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("上传图片后，系统会显示特征值、全数据百分位和视觉相似风格。")
        return

    image = Image.open(BytesIO(uploaded.getvalue()))
    visual_features = extract_visual_features(image)
    similarity = visual_similarity(visual_features, features)
    percentiles = percentile_scores(visual_features, features)

    image_column, result_column = st.columns([0.8, 1.2])
    with image_column:
        st.image(image, caption="上传的专辑封面", use_container_width=True)
        st.caption(f"原始尺寸：{image.size[0]} × {image.size[1]}")

    with result_column:
        st.subheader("最接近的视觉风格")
        top_matches = similarity.head(5).copy()
        top_matches["相似度"] = top_matches["similarity"] * 100
        top_matches = top_matches.rename(columns={"genre": "音乐风格"})
        st.dataframe(
            top_matches[["音乐风格", "相似度"]].style.format({"相似度": "{:.1f}%"}),
            hide_index=True,
            use_container_width=True,
        )

        radar = go.Figure()
        radar.add_trace(
            go.Scatterpolar(
                r=percentiles["percentile"].tolist(),
                theta=percentiles["label"].tolist(),
                fill="toself",
                name="上传图片",
                line_color="#2f6b9a",
            )
        )
        radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=20),
            height=360,
        )
        st.plotly_chart(radar, use_container_width=True)
        st.caption("雷达图数值表示该特征在 10000 张抽样封面中的百分位。")

    st.subheader("特征明细")
    display_table = percentiles.copy()
    display_table.columns = ["字段", "视觉特征", "特征值", "全数据百分位"]
    st.dataframe(
        display_table[["视觉特征", "特征值", "全数据百分位"]].style.format(
            {"特征值": "{:.4f}", "全数据百分位": "{:.1f}%"}
        ),
        hide_index=True,
        use_container_width=True,
    )


def render_model_validation(model_summary: dict) -> None:
    page_header(
        "基础分类验证",
        "用传统模型检验低层视觉特征是否包含音乐风格区分信息，并明确其能力边界。",
    )

    logistic = model_summary["metrics"]["logistic_regression"]
    forest = model_summary["metrics"]["random_forest"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("LR Accuracy", f"{logistic['accuracy']:.4f}")
    metric_columns[1].metric("LR Macro F1", f"{logistic['macro_f1']:.4f}")
    metric_columns[2].metric("RF Accuracy", f"{forest['accuracy']:.4f}")
    metric_columns[3].metric("RF Macro F1", f"{forest['macro_f1']:.4f}")

    tab_confusion, tab_importance, tab_statistics, tab_ablation, tab_correlation = st.tabs(
        ["混淆矩阵", "特征重要性", "统计检验", "特征消融", "相关性"]
    )
    with tab_confusion:
        left, right = st.columns(2)
        with left:
            image_if_exists(
                FIGURE_DIR / "logistic_regression_confusion_matrix.png",
                "Logistic Regression 混淆矩阵",
            )
        with right:
            image_if_exists(
                FIGURE_DIR / "random_forest_confusion_matrix.png",
                "Random Forest 混淆矩阵",
            )
        st.write(
            "两个模型均出现广泛类别混淆，说明 20 类专辑封面在低层视觉特征空间中没有形成清晰边界。"
        )

    with tab_importance:
        image_if_exists(
            FIGURE_DIR / "random_forest_feature_importance.png",
            "Random Forest 特征重要性",
        )
        importance_path = REPORT_DIR / "random_forest_feature_importance.csv"
        if importance_path.exists():
            importance = pd.read_csv(importance_path)
            st.dataframe(
                importance.head(15).style.format({"importance": "{:.4f}"}),
                hide_index=True,
                use_container_width=True,
            )

    with tab_statistics:
        image_if_exists(
            FIGURE_DIR / "statistical_effect_sizes.png",
            "五项核心视觉特征的组间差异效应量",
        )
        statistics_path = REPORT_DIR / "statistical_tests.csv"
        if statistics_path.exists():
            statistics = pd.read_csv(statistics_path)
            display_columns = [
                "feature_label",
                "kruskal_h",
                "p_value",
                "epsilon_squared",
                "effect_label",
            ]
            st.dataframe(
                statistics[display_columns]
                .rename(
                    columns={
                        "feature_label": "视觉特征",
                        "kruskal_h": "Kruskal H",
                        "p_value": "p 值",
                        "epsilon_squared": "效应量",
                        "effect_label": "效应等级",
                    }
                )
                .style.format(
                    {"Kruskal H": "{:.3f}", "p 值": "{:.3e}", "效应量": "{:.4f}"}
                ),
                hide_index=True,
                use_container_width=True,
            )
        st.caption("五项特征均达到统计显著，但效应量较小，因此不能仅凭显著性夸大类别差异。")

    with tab_ablation:
        image_if_exists(
            FIGURE_DIR / "feature_ablation_comparison.png",
            "不同特征组的模型表现对比",
        )
        ablation_path = REPORT_DIR / "feature_ablation_results.csv"
        if ablation_path.exists():
            ablation = pd.read_csv(ablation_path)
            st.dataframe(
                ablation.rename(
                    columns={
                        "feature_group": "特征组",
                        "feature_count": "特征数",
                        "model": "模型",
                        "accuracy": "Accuracy",
                        "macro_f1": "Macro F1",
                    }
                ).style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
                hide_index=True,
                use_container_width=True,
            )
        st.caption("完整特征组合表现最好；颜色统计单独使用时优于亮度和单一边缘特征。")

    with tab_correlation:
        image_if_exists(
            FIGURE_DIR / "feature_correlation_heatmap.png",
            "视觉特征相关性热力图",
        )


def render_methodology() -> None:
    page_header(
        "方法与限制",
        "说明特征定义、数据流、模型定位和系统不能回答的问题。",
    )

    st.subheader("视觉特征")
    feature_rows = [
        ("RGB / HSV 统计", "描述整体颜色倾向、色相、饱和度和明度变化。"),
        ("亮度与对比度", "描述画面的整体明暗和像素亮度离散程度。"),
        ("色彩丰富度", "结合红绿与黄蓝通道差异，衡量颜色变化程度。"),
        ("明暗比例", "统计低于暗部阈值和高于亮部阈值的像素比例。"),
        ("主色", "通过颜色量化得到封面的代表性颜色。"),
        ("边缘密度", "以边缘像素比例粗略表示画面结构复杂度。"),
    ]
    st.dataframe(
        pd.DataFrame(feature_rows, columns=["特征组", "作用"]),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("系统边界")
    st.markdown(
        """
        - 不读取音频、歌词或专辑元数据。
        - 不使用 CNN、ResNet、ViT、CLIP 等深度视觉模型。
        - 不将封面视觉特征解释为音乐风格的决定因素。
        - 上传分析只比较低层视觉统计，不构成音乐风格预测。
        - 当前结果更适合回答“视觉表达是否存在统计差异”，而不是“能否准确识别音乐”。
        """
    )

    st.subheader("可复现输出")
    st.code(
        """python src/01_check_data.py
python src/02_extract_features.py
python src/03_eda_visualization.py
python src/04_train_baseline_models.py""",
        language="powershell",
    )


def main() -> None:
    inject_styles()
    try:
        features, data_summary, model_summary = load_data()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    st.sidebar.title("视觉分析系统")
    page = st.sidebar.radio(
        "页面",
        [
            "项目总览",
            "数据探索",
            "风格对比",
            "上传封面分析",
            "模型验证",
            "方法说明",
        ],
    )
    st.sidebar.caption("数据：20k Album Covers within 20 Genres")
    st.sidebar.caption("建模样本：每类 500 张，共 10000 张")

    if page == "项目总览":
        render_overview(features, data_summary, model_summary)
    elif page == "数据探索":
        render_data_explorer(features, data_summary)
    elif page == "风格对比":
        render_feature_comparison(features)
    elif page == "上传封面分析":
        render_upload_analysis(features)
    elif page == "模型验证":
        render_model_validation(model_summary)
    else:
        render_methodology()


if __name__ == "__main__":
    main()
