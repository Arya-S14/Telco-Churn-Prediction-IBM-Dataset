"""
📡 Telco Churn Predictor — Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
import os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #2c3e50; text-align:center; margin-bottom: 0.2rem;}
    .sub-header {font-size: 1rem; color: #7f8c8d; text-align:center; margin-bottom: 2rem;}
    .metric-card {background:#f8f9fa; border-left:4px solid #3498db; padding:1rem; border-radius:8px; margin:0.5rem 0;}
    .risk-high {background:#ffeaea; border-left:4px solid #e74c3c; padding:1rem; border-radius:8px;}
    .risk-medium {background:#fff8ea; border-left:4px solid #f39c12; padding:1rem; border-radius:8px;}
    .risk-low {background:#eafff2; border-left:4px solid #2ecc71; padding:1rem; border-radius:8px;}
    .stButton > button {border-radius: 8px; font-weight: 600; padding: 0.5rem 1.5rem;}
</style>
""", unsafe_allow_html=True)

# ─── Load & Prepare Data ─────────────────────────────────────────────────────
SEED = 42

@st.cache_data
def load_and_train(csv_path):
    df = pd.read_csv(csv_path)

    drop_cols = ['CustomerID', 'Count', 'Country', 'State', 'City', 'Zip Code',
                 'Lat Long', 'Latitude', 'Longitude', 'Churn Label',
                 'Churn Score', 'CLTV', 'Churn Reason', 'Churn Value']
    X = df.drop(columns=drop_cols)
    y = df['Churn Value']
    X['Total Charges'] = pd.to_numeric(X['Total Charges'], errors='coerce')

    # Feature engineering
    service_cols = ['Phone Service', 'Multiple Lines', 'Online Security',
                    'Online Backup', 'Device Protection', 'Tech Support',
                    'Streaming TV', 'Streaming Movies']
    X['Avg_Monthly_Charge'] = X['Total Charges'] / (X['Tenure Months'] + 1)
    X['Num_Services'] = sum([(X[c] == 'Yes').astype(int) for c in service_cols])
    X['Charge_per_Service'] = X['Monthly Charges'] / (X['Num_Services'] + 1)
    X['Has_Partner_Dependent'] = ((X['Partner'] == 'Yes') | (X['Dependents'] == 'Yes')).astype(int)
    X['Is_New_Customer'] = (X['Tenure Months'] <= 3).astype(int)
    X['Long_Term_Customer'] = (X['Tenure Months'] >= 24).astype(int)

    cat_cols = X.select_dtypes(include='object').columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                         random_state=SEED, stratify=y)
    imputer = SimpleImputer(strategy='median')
    X_train_i = imputer.fit_transform(X_train)
    X_test_i = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_i)
    X_test_sc = scaler.transform(X_test_i)

    models = {
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=300, max_depth=4,
                                                          learning_rate=0.05, subsample=0.8,
                                                          random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=12,
                                                 min_samples_leaf=5, class_weight='balanced',
                                                 random_state=SEED),
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced',
                                                    C=0.1, random_state=SEED),
    }

    results = {}
    for name, model in models.items():
        Xtr = X_train_sc if name == 'Logistic Regression' else X_train_i
        Xte = X_test_sc if name == 'Logistic Regression' else X_test_i
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]
        results[name] = {
            'model': model, 'acc': accuracy_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_prob),
            'y_pred': y_pred, 'y_prob': y_prob
        }

    return df, X, y, X_train_i, X_test_i, X_train_sc, X_test_sc, y_train, y_test, \
           imputer, scaler, cat_cols, results

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Configuration")
csv_path = st.sidebar.text_input("CSV Path", value="Telco_customer.csv")
nav = st.sidebar.radio("Navigate", ["🏠 Dashboard", "📊 EDA", "🤖 Models", "🔮 Predict"])

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📡 Telco Customer Churn Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">End-to-End ML Project · Gradient Boosting · AUC ~85%</div>', unsafe_allow_html=True)

# ─── Load Data ────────────────────────────────────────────────────────────────
if not os.path.exists(csv_path):
    st.error(f"❌ File not found: `{csv_path}`\n\nPlease update the path in the sidebar.")
    st.stop()

with st.spinner("Training models... (cached after first run)"):
    df, X, y, X_train_i, X_test_i, X_train_sc, X_test_sc, y_train, y_test, \
    imputer, scaler, cat_cols, results = load_and_train(csv_path)

best_name = max(results, key=lambda k: results[k]['auc'])
best_model = results[best_name]['model']

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if nav == "🏠 Dashboard":
    st.subheader("📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Churn Rate", f"{y.mean()*100:.1f}%", delta="-vs 30% industry avg")
    col3.metric("Best Model AUC", f"{results[best_name]['auc']*100:.1f}%")
    col4.metric("Best Accuracy", f"{results[best_name]['acc']*100:.1f}%")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Churn Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = y.value_counts()
        ax.pie(counts, labels=['Retained', 'Churned'], autopct='%1.1f%%',
               colors=['#2ecc71', '#e74c3c'], startangle=90,
               wedgeprops={'edgecolor': 'white', 'linewidth': 2})
        ax.set_title("Churn vs Retained", fontweight='bold')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("🔑 Top Churn Drivers")
        # Always use Gradient Boosting for feature importance (tree-based model)
        gb_model = results['Gradient Boosting']['model']
        feat_imp = pd.Series(gb_model.feature_importances_, index=X.columns).sort_values(ascending=True).tail(10)
        fig, ax = plt.subplots(figsize=(5, 4))
        colors = ['#e74c3c' if v > 0.1 else '#f39c12' if v > 0.05 else '#3498db' for v in feat_imp.values]
        ax.barh(feat_imp.index, feat_imp.values, color=colors)
        ax.set_title("Feature Importance (GBM)", fontweight='bold')
        ax.set_xlabel("Importance")
        st.pyplot(fig)
        plt.close()

    st.divider()
    st.subheader("💡 Key Business Insights")
    i1, i2, i3 = st.columns(3)
    with i1:
        st.info("**📄 Contract Type**\nMonth-to-month customers churn at **43%** vs just **3%** for 2-year contracts.")
    with i2:
        st.warning("**🆕 New Customers at Risk**\nCustomers with ≤3 months tenure are the highest risk group. Early intervention is critical.")
    with i3:
        st.error("**💳 Payment Method**\nElectronic check users churn **2×** more than credit card users. Auto-pay migration helps.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📊 EDA":
    st.subheader("📊 Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Numerical Features", "Categorical Features", "Raw Data"])

    with tab1:
        feature = st.selectbox("Select Feature", ['Tenure Months', 'Monthly Charges', 'Total Charges'])
        df_plot = df.copy()
        df_plot['Total Charges'] = pd.to_numeric(df_plot['Total Charges'], errors='coerce')
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for label, color, name in [(0, '#2ecc71', 'Retained'), (1, '#e74c3c', 'Churned')]:
            subset = df_plot[df_plot['Churn Value'] == label][feature].dropna()
            axes[0].hist(subset, bins=35, alpha=0.65, color=color, label=name, density=True)
        axes[0].set_title(f'{feature} Distribution by Churn', fontweight='bold')
        axes[0].legend()
        axes[0].set_xlabel(feature)

        df_plot.boxplot(column=feature, by='Churn Label', ax=axes[1])
        axes[1].set_title(f'{feature} Boxplot by Churn', fontweight='bold')
        axes[1].set_xlabel("Churn Status")
        plt.suptitle("")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        cat_feature = st.selectbox("Select Categorical Feature",
                                   ['Contract', 'Internet Service', 'Payment Method',
                                    'Tech Support', 'Online Security', 'Senior Citizen',
                                    'Gender', 'Paperless Billing'])
        churn_by = df.groupby(cat_feature)['Churn Value'].mean() * 100
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = sns.color_palette("RdYlGn_r", len(churn_by))
        bars = ax.bar(churn_by.index, churn_by.values, color=colors, edgecolor='white')
        for bar, val in zip(bars, churn_by.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
        ax.set_title(f'Churn Rate by {cat_feature}', fontsize=13, fontweight='bold')
        ax.set_ylabel('Churn Rate (%)')
        ax.set_xlabel(cat_feature)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.dataframe(df.head(100), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODELS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🤖 Models":
    st.subheader("🤖 Model Performance")

    # Metrics table
    metrics_data = {
        'Model': list(results.keys()),
        'Accuracy': [f"{v['acc']*100:.2f}%" for v in results.values()],
        'AUC-ROC': [f"{v['auc']*100:.2f}%" for v in results.values()],
    }
    st.dataframe(pd.DataFrame(metrics_data).set_index('Model'), use_container_width=True)

    selected_model = st.selectbox("Select model to inspect:", list(results.keys()))
    res = results[selected_model]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC Curve")
        fig, ax = plt.subplots(figsize=(5, 4))
        colors_m = {'Gradient Boosting': '#e74c3c', 'Random Forest': '#3498db',
                    'Logistic Regression': '#2ecc71'}
        for name, r in results.items():
            fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={r['auc']:.3f})",
                    color=colors_m.get(name, '#333'))
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves — All Models', fontweight='bold')
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader(f"Confusion Matrix — {selected_model}")
        cm = confusion_matrix(y_test, res['y_pred'])
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(cm, display_labels=['Retained', 'Churned'])
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title('Confusion Matrix', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("Classification Report")
    report = classification_report(y_test, res['y_pred'],
                                   target_names=['Retained', 'Churned'], output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔮 Predict":
    st.subheader("🔮 Real-Time Customer Churn Prediction")
    st.info("Fill in the customer details below to get an instant churn risk score.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 Demographics**")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (Months)", 0, 72, 12)

    with col2:
        st.markdown("**📞 Services**")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with col3:
        st.markdown("**💳 Billing**")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
        total_charges = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                         value=float(monthly_charges * tenure), step=10.0)

    if st.button("🔮 Predict Churn Risk", use_container_width=True):
        # Build input
        services_yn = [phone_service, multiple_lines, online_security, online_backup,
                       device_protection, tech_support, streaming_tv, streaming_movies]
        num_services = sum([1 for s in services_yn if s == 'Yes'])

        input_dict = {
            'Gender': gender, 'Senior Citizen': senior, 'Partner': partner,
            'Dependents': dependents, 'Tenure Months': tenure,
            'Phone Service': phone_service, 'Multiple Lines': multiple_lines,
            'Internet Service': internet_service, 'Online Security': online_security,
            'Online Backup': online_backup, 'Device Protection': device_protection,
            'Tech Support': tech_support, 'Streaming TV': streaming_tv,
            'Streaming Movies': streaming_movies, 'Contract': contract,
            'Paperless Billing': paperless, 'Payment Method': payment,
            'Monthly Charges': monthly_charges, 'Total Charges': total_charges,
            'Avg_Monthly_Charge': total_charges / (tenure + 1),
            'Num_Services': num_services,
            'Charge_per_Service': monthly_charges / (num_services + 1),
            'Has_Partner_Dependent': 1 if partner == 'Yes' or dependents == 'Yes' else 0,
            'Is_New_Customer': 1 if tenure <= 3 else 0,
            'Long_Term_Customer': 1 if tenure >= 24 else 0,
        }

        input_df = pd.DataFrame([input_dict])
        for col in input_df.select_dtypes(include='object').columns:
            le_temp = LabelEncoder()
            input_df[col] = le_temp.fit_transform(input_df[col].astype(str))

        # Align with training columns
        for col in X.columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[X.columns]

        input_imp = imputer.transform(input_df)
        prob = best_model.predict_proba(input_imp)[0][1]

        st.divider()
        col_res1, col_res2 = st.columns([1, 2])
        with col_res1:
            if prob >= 0.6:
                risk_level = "🔴 HIGH RISK"
                css_class = "risk-high"
                action = "Immediate retention outreach recommended!"
            elif prob >= 0.35:
                risk_level = "🟡 MEDIUM RISK"
                css_class = "risk-medium"
                action = "Monitor closely and consider proactive offer."
            else:
                risk_level = "🟢 LOW RISK"
                css_class = "risk-low"
                action = "Customer is likely to stay. Maintain engagement."

            st.markdown(f"""
            <div class="{css_class}">
                <h3>{risk_level}</h3>
                <h2>{prob*100:.1f}% Churn Probability</h2>
                <p>{action}</p>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            # Gauge chart
            fig, ax = plt.subplots(figsize=(6, 3), subplot_kw=dict(aspect="equal"))
            theta = np.linspace(0, np.pi, 300)
            for i, (start, end, color) in enumerate([(0, 0.35, '#2ecc71'),
                                                       (0.35, 0.6, '#f39c12'),
                                                       (0.6, 1.0, '#e74c3c')]):
                mask = (theta >= start * np.pi) & (theta <= end * np.pi)
                ax.fill_between(np.cos(theta[mask]), np.zeros_like(theta[mask]),
                                np.sin(theta[mask]), color=color, alpha=0.7)
            needle_theta = np.pi * (1 - prob)
            ax.annotate('', xy=(0.7 * np.cos(needle_theta), 0.7 * np.sin(needle_theta)),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color='black', lw=3))
            ax.set_xlim(-1.2, 1.2)
            ax.set_ylim(-0.2, 1.2)
            ax.axis('off')
            ax.text(0, -0.15, f'{prob*100:.1f}%', ha='center', va='center',
                    fontsize=22, fontweight='bold')
            ax.text(0, -0.35, 'Churn Probability', ha='center', fontsize=10)
            for label, x in [('Low', -1.0), ('Medium', 0.0), ('High', 1.0)]:
                ax.text(x * 0.95, -0.1, label, ha='center', fontsize=8, color='#555')
            st.pyplot(fig)
            plt.close()

        # Key factors
        st.subheader("⚠️ Key Risk Factors for This Customer")
        risk_factors = []
        if contract == 'Month-to-month':
            risk_factors.append("📄 Month-to-month contract — highest churn risk contract type")
        if tenure <= 3:
            risk_factors.append(f"🆕 New customer (only {tenure} month(s)) — early stage is riskiest")
        if internet_service == 'Fiber optic' and tech_support == 'No':
            risk_factors.append("🔧 Fiber optic without Tech Support — common churn profile")
        if payment == 'Electronic check':
            risk_factors.append("💳 Electronic check payment — 2× higher churn rate than auto-pay")
        if monthly_charges > 80:
            risk_factors.append(f"💰 High monthly charge (${monthly_charges:.0f}) — price sensitivity risk")
        if not risk_factors:
            risk_factors.append("✅ No major red flags found for this customer profile.")

        for factor in risk_factors:
            st.warning(factor)