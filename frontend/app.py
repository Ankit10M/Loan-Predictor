"""
Loan Prediction — Modern Streamlit Frontend
Connects to the FastAPI backend for predictions.
"""

import os
import time

import plotly.graph_objects as go
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="LoanPredict AI — Smart Loan Eligibility",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Load CSS
# ---------------------------------------------------------------------------
CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")
with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def check_backend_health() -> bool:
    """Check if the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return resp.status_code == 200 and resp.json().get("model_loaded", False)
    except Exception:
        return False


def make_prediction(payload: dict) -> dict | None:
    """Send prediction request to backend."""
    try:
        resp = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Backend error {resp.status_code}: {resp.json().get('detail', 'Unknown')}")
            return None
    except requests.ConnectionError:
        st.error("<i class='fas fa-triangle-exclamation'></i> Cannot reach the backend. Make sure the FastAPI server is running.", icon="⚠️")
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def build_gauge(value: float, title: str, color: str) -> go.Figure:
    """Create a sleek gauge chart."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 36, "color": "#f1f5f9", "family": "JetBrains Mono"}},
        title={"text": title, "font": {"size": 14, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "rgba(0,0,0,0)",
                     "tickfont": {"color": "#64748b", "size": 10}},
            "bar": {"color": color, "thickness": 0.75},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "rgba(16,185,129,0.06)"},
                {"range": [25, 50], "color": "rgba(245,158,11,0.06)"},
                {"range": [50, 75], "color": "rgba(244,63,94,0.06)"},
                {"range": [75, 100], "color": "rgba(220,38,38,0.06)"},
            ],
            "threshold": {
                "line": {"color": "#f1f5f9", "width": 2},
                "thickness": 0.8,
                "value": value * 100,
            },
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=30, r=30, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f1f5f9"},
    )
    return fig


def build_probability_bar(approval: float, rejection: float) -> go.Figure:
    """Horizontal stacked bar for approval vs rejection."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[approval * 100], y=["Probability"],
        orientation="h", name="Approval",
        marker=dict(color="#10b981", cornerradius=4),
        text=[f"{approval:.1%}"], textposition="inside",
        textfont=dict(size=14, color="white", family="JetBrains Mono"),
    ))
    fig.add_trace(go.Bar(
        x=[rejection * 100], y=["Probability"],
        orientation="h", name="Rejection",
        marker=dict(color="#f43f5e", cornerradius=4),
        text=[f"{rejection:.1%}"], textposition="inside",
        textfont=dict(size=14, color="white", family="JetBrains Mono"),
    ))
    fig.update_layout(
        barmode="stack",
        height=80,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, 100]),
        yaxis=dict(showgrid=False, showticklabels=False),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5,
            font=dict(color="#94a3b8", size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def risk_badge_html(risk_level: str) -> str:
    """Return HTML for a risk badge."""
    css_class = {
        "Low": "risk-low",
        "Moderate": "risk-moderate",
        "High": "risk-high",
        "Very High": "risk-veryhigh",
    }.get(risk_level, "risk-moderate")
    return f'<span class="risk-badge {css_class}">{risk_level} Risk</span>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size: 2.5rem;"><i class="fas fa-building" style="color: #6366f1;"></i></div>
        <div style="font-size: 1.2rem; font-weight: 700; 
             background: linear-gradient(135deg, #6366f1, #8b5cf6);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            LoanPredict AI
        </div>
        <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">
            Intelligent Loan Assessment
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Backend status
    is_healthy = check_backend_health()
    if is_healthy:
        st.markdown(
            '<p><span class="status-dot status-online"></span> Backend Online</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p><span class="status-dot status-offline"></span> Backend Offline</p>',
            unsafe_allow_html=True,
        )
        st.warning("Start the FastAPI server:\n```\ncd backend\nuvicorn main:app --reload\n```")

    st.divider()

    st.markdown("#### <i class='fas fa-circle-info'></i> About", unsafe_allow_html=True)
    st.markdown(
        """
        This app uses a **CatBoost** machine learning model 
        to predict loan eligibility based on applicant details.

        **Features:**
        - <i class='fas fa-bullseye'></i> Real-time prediction
        - <i class='fas fa-chart-bar'></i> Confidence & risk analysis
        - <i class='fas fa-chart-line'></i> Visual probability breakdown
        - <i class='fas fa-bolt'></i> Powered by FastAPI backend
        """,
    )

    st.divider()

    st.markdown(
        '<div class="footer">Built with <i class="fas fa-heart" style="color: #f43f5e;"></i> using Streamlit & FastAPI</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-badge"><i class="fas fa-wand-magic-sparkles"></i> AI-Powered Prediction Engine</div>
    <div class="hero-title">Loan Eligibility Predictor</div>
    <div class="hero-subtitle">
        Enter your details below and our machine learning model will instantly 
        assess your loan approval probability with confidence scoring.
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Input Form
# ---------------------------------------------------------------------------
st.markdown("""
<div class="section-header">
    <span class="icon"><i class="fas fa-clipboard"></i></span>
    <span class="title">Application Details</span>
</div>
""", unsafe_allow_html=True)

with st.form("loan_form", clear_on_submit=False):
    # --- Row 1: Personal Info ---
    st.markdown("##### <i class='fas fa-user'></i> Personal Information", unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns(4)

    with p1:
        gender = st.selectbox("Gender", ["Male", "Female"], help="Applicant's gender")
    with p2:
        married = st.selectbox("Marital Status", ["Yes", "No"], help="Are you married?")
    with p3:
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], help="Number of dependents")
    with p4:
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])

    st.markdown("")

    # --- Row 2: Employment & Income ---
    st.markdown("##### <i class='fas fa-briefcase'></i> Employment & Income", unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)

    with e1:
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    with e2:
        applicant_income = st.number_input(
            "Applicant Income ($/month)", min_value=0, value=5000, step=500,
            help="Monthly income of the primary applicant",
        )
    with e3:
        coapplicant_income = st.number_input(
            "Co-Applicant Income ($/month)", min_value=0, value=0, step=500,
            help="Monthly income of the co-applicant (0 if none)",
        )

    st.markdown("")

    # --- Row 3: Loan Details ---
    st.markdown("##### <i class='fas fa-house'></i> Loan Details", unsafe_allow_html=True)
    l1, l2, l3, l4 = st.columns(4)

    with l1:
        loan_amount = st.number_input(
            "Loan Amount (in thousands)", min_value=1, value=150, step=10,
            help="Requested loan amount in thousands",
        )
    with l2:
        loan_term = st.selectbox(
            "Loan Term (months)",
            [12, 36, 60, 84, 120, 180, 240, 300, 360, 480],
            index=7,
            help="Repayment period in months",
        )
    with l3:
        credit_history = st.selectbox(
            "Credit History",
            ["Good (1)", "Bad (0)"],
            help="Does the applicant have a good credit history?",
        )
    with l4:
        property_area = st.selectbox(
            "Property Area",
            ["Semiurban", "Urban", "Rural"],
            help="Area where the property is located",
        )

    st.markdown("")
    submitted = st.form_submit_button("Predict Loan Eligibility", use_container_width=True)


# ---------------------------------------------------------------------------
# Prediction Results
# ---------------------------------------------------------------------------
if submitted:
    # Build payload
    payload = {
        "gender": gender,
        "married": married,
        "dependents": dependents,
        "education": education,
        "self_employed": self_employed,
        "applicant_income": float(applicant_income),
        "coapplicant_income": float(coapplicant_income),
        "loan_amount": float(loan_amount),
        "loan_amount_term": float(loan_term),
        "credit_history": 1 if credit_history == "Good (1)" else 0,
        "property_area": property_area,
    }

    with st.spinner("🔮 Analyzing your application..."):
        time.sleep(0.5)  # slight delay for UX
        result = make_prediction(payload)

    if result:
        st.markdown("---")
        st.markdown("""
        <div class="section-header">
            <span class="icon"><i class="fas fa-bullseye"></i></span>
            <span class="title">Prediction Results</span>
        </div>
        """, unsafe_allow_html=True)

        is_approved = result["loan_status"] == "Approved"

        # --- Main Result Banner ---
        status_class = "result-approved" if is_approved else "result-rejected"
        emoji_icon = "<i class='fas fa-circle-check'></i>" if is_approved else "<i class='fas fa-circle-xmark'></i>"
        status_text = result["loan_status"].upper()
        color = "#10b981" if is_approved else "#f43f5e"

        st.markdown(f"""
        <div class="{status_class}">
            <div class="result-emoji">{emoji_icon}</div>
            <div class="result-status">{status_text}</div>
            <div>{risk_badge_html(result["risk_level"])}</div>
            <div class="result-summary">{result["summary"]}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # --- Metric Cards ---
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon"><i class="fas fa-chart-bar"></i></div>
                <div class="metric-value" style="color: {color};">
                    {result["approval_probability"]:.1%}
                </div>
                <div class="metric-label">Approval Probability</div>
            </div>
            """, unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon"><i class="fas fa-bullseye"></i></div>
                <div class="metric-value">{result["confidence"]:.1%}</div>
                <div class="metric-label">Model Confidence</div>
            </div>
            """, unsafe_allow_html=True)

        with m3:
            risk_color = {
                "Low": "#10b981", "Moderate": "#f59e0b",
                "High": "#f43f5e", "Very High": "#dc2626",
            }.get(result["risk_level"], "#f59e0b")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon"><i class="fas fa-triangle-exclamation"></i></div>
                <div class="metric-value" style="color: {risk_color};">
                    {result["risk_score"]}
                </div>
                <div class="metric-label">Risk Score / 100</div>
            </div>
            """, unsafe_allow_html=True)

        with m4:
            emi = (loan_amount * 1000 * 0.085 / 12 * (1 + 0.085 / 12) ** loan_term) / \
                  ((1 + 0.085 / 12) ** loan_term - 1) if loan_term > 0 else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon"><i class="fas fa-dollar-sign"></i></div>
                <div class="metric-value">${emi:,.0f}</div>
                <div class="metric-label">Est. Monthly EMI</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # --- Charts ---
        tab1, tab2 = st.tabs(["📈 Probability Breakdown", "🎛️ Confidence Gauge"])

        with tab1:
            st.plotly_chart(
                build_probability_bar(
                    result["approval_probability"],
                    result["rejection_probability"],
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with tab2:
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(
                    build_gauge(
                        result["approval_probability"],
                        "Approval Probability",
                        "#10b981",
                    ),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            with g2:
                st.plotly_chart(
                    build_gauge(
                        result["risk_score"] / 100,
                        "Risk Score",
                        "#f43f5e" if result["risk_score"] > 50 else "#f59e0b",
                    ),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

        # --- Application Summary ---
        with st.expander("📝 Application Summary", expanded=False):
            s1, s2 = st.columns(2)
            with s1:
                st.markdown("**Personal Details**")
                st.markdown(f"- **Gender:** {gender}")
                st.markdown(f"- **Married:** {married}")
                st.markdown(f"- **Dependents:** {dependents}")
                st.markdown(f"- **Education:** {education}")
                st.markdown(f"- **Self Employed:** {self_employed}")
            with s2:
                st.markdown("**Financial Details**")
                st.markdown(f"- **Applicant Income:** ${applicant_income:,}/mo")
                st.markdown(f"- **Co-Applicant Income:** ${coapplicant_income:,}/mo")
                st.markdown(f"- **Loan Amount:** ${loan_amount}K")
                st.markdown(f"- **Loan Term:** {loan_term} months")
                st.markdown(f"- **Credit History:** {credit_history}")
                st.markdown(f"- **Property Area:** {property_area}")

        # --- Tips ---
        if not is_approved:
            st.markdown("")
            st.info(
                "💡 **Tips to improve your chances:**\n"
                "- Improve your credit history (most impactful factor)\n"
                "- Consider adding a co-applicant with income\n"
                "- Reduce the loan amount relative to your income\n"
                "- Choose a longer loan term to lower EMI burden"
            )