"""Charts for the dashboard (Plotly for interactive ones, Matplotlib for the rest)."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.figure import Figure

from data_loader import risk_factor_count

BLUE, RED, NAVY = "#3b82f6", "#ef4444", "#1e3a8a"
OUTCOMES = {"Absence": BLUE, "Presence": RED}
LABELS = {
    "Sex": {0: "Female", 1: "Male"},
    "Chest pain type": {1: "Typical angina", 2: "Atypical", 3: "Non-anginal", 4: "Asymptomatic"},
    "Exercise angina": {0: "No", 1: "Yes"},
    "FBS over 120": {0: "No", 1: "Yes"},
}


def create_categorical_analysis(df, feature, target_col="Heart Disease"):
    data = df[[feature, target_col]].copy()
    if feature in LABELS:
        data[feature] = data[feature].map(LABELS[feature]).fillna(data[feature].astype(str))
    counts = data.groupby([feature, target_col]).size().reset_index(name="Patients")
    order = {"Risk_Category": ["Low Risk", "Moderate Risk", "High Risk"]}
    return px.bar(counts, x=feature, y="Patients", color=target_col, barmode="stack",
                  color_discrete_map=OUTCOMES, category_orders=order,
                  title=f"{feature.replace('_', ' ')} by outcome")


def create_funnel_chart(df):
    factors = risk_factor_count(df)
    steps = [
        ("All patients", len(df)),
        ("2 or more risk factors", int((factors >= 2).sum())),
        ("4 or more risk factors", int((factors >= 4).sum())),
        ("4 or more, with heart disease", int(((factors >= 4) & (df["Heart_Disease_Binary"] == 1)).sum())),
    ]
    return go.Figure(go.Funnel(y=[s[0] for s in steps], x=[s[1] for s in steps],
                               textinfo="value+percent initial", marker={"color": BLUE}))


def create_correlation_heatmap(df, features):
    columns = [*features, "Heart_Disease_Binary"]
    matrix = df[columns].corr().to_numpy()
    names = [*features, "Heart disease"]
    figure = Figure(figsize=(9, 5.5))
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(names)), names, rotation=30, ha="right")
    axis.set_yticks(range(len(names)), names)
    for row in range(len(names)):
        for column in range(len(names)):
            value = matrix[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                      color="white" if abs(value) > 0.55 else "black", fontsize=9)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    return figure


def create_distribution_plots(df, feature):
    figure = Figure(figsize=(7, 4.5))
    axis = figure.subplots()
    values = df[feature].to_numpy()
    bins = np.histogram_bin_edges(values, bins=20) if len(values) else 20
    for outcome, colour in OUTCOMES.items():
        axis.hist(df.loc[df["Heart Disease"] == outcome, feature], bins=bins, alpha=0.6,
                  color=colour, label=outcome)
    axis.set_title(f"{feature} by outcome")
    axis.set_xlabel(feature)
    axis.set_ylabel("Patients")
    axis.legend()
    figure.tight_layout()
    return figure


def create_box_plot(df, feature):
    return px.box(df, x="Heart Disease", y=feature, color="Heart Disease",
                  color_discrete_map=OUTCOMES, points="outliers", title=f"{feature} spread")


def create_3d_scatter(df):
    figure = px.scatter_3d(df, x="Age", y="Max HR", z="Cholesterol", color="Heart Disease",
                           color_discrete_map=OUTCOMES, opacity=0.8)
    figure.update_traces(marker={"size": 4})
    figure.update_layout(height=600, margin={"l": 0, "r": 0, "t": 20, "b": 0})
    return figure


def create_confusion_matrix_heatmap(matrix, model_name):
    figure = Figure(figsize=(5.5, 4.5))
    axis = figure.subplots()
    axis.imshow(matrix, cmap="Blues")
    names = ["No disease", "Disease"]
    axis.set_xticks([0, 1], names)
    axis.set_yticks([0, 1], names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(model_name)
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            axis.text(column, row, int(value), ha="center", va="center", fontsize=16,
                      color="white" if value > matrix.max() / 2 else NAVY)
    figure.tight_layout()
    return figure


def create_roc_curve(fpr, tpr, auc, model_name):
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} (AUC {auc:.3f})",
                                line={"color": BLUE, "width": 3}))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                line={"color": "gray", "dash": "dash"}))
    figure.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate",
                         legend={"x": 0.35, "y": 0.05})
    return figure


def create_precision_recall_curve(precision, recall, model_name):
    figure = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", name=model_name,
                                  line={"color": RED, "width": 3}))
    figure.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.05])
    return figure


def create_feature_importance_chart(table, model_name):
    figure = px.bar(table.iloc[::-1], x="Importance", y="Feature", orientation="h",
                    title=f"Feature importance: {model_name}")
    figure.update_traces(marker_color=BLUE)
    figure.update_layout(height=480)
    return figure
