# Album Cover Visual Analytics

《大数据与数据工程》课程项目的 Streamlit 部署版本。

## 功能

- 数据集与实验结果总览
- 20 类音乐风格视觉特征对比
- 特征表筛选与下载
- 上传封面并提取传统视觉特征
- 视觉特征相似风格对照
- Logistic Regression / Random Forest 结果
- Kruskal-Wallis 统计检验与特征消融

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 部署

将本目录内容上传到公开 GitHub 仓库，在 Streamlit Community Cloud 中选择：

- Repository：新建的 GitHub 仓库
- Branch：`main`
- Main file path：`streamlit_app.py`

本仓库不包含约 237 MB 的原始 parquet 数据，网页读取已生成的轻量特征表与实验结果。
