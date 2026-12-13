"""Final Deliverables viewer and download page."""

from __future__ import annotations

import streamlit as st

from utils import DELIVERABLES_DIR, render_page_header

render_page_header(
    badge="Submission Package · Final_Deliverables/",
    title="Final Hackathon Deliverables",
    subtitle="Inspect and download the five submission documents generated from verified Hack.ipynb outputs.",
)

DELIVERABLE_FILES = [
    ("requirements.txt", "Python dependency specification", "text/plain"),
    ("README.md", "Complete project documentation and setup guide", "text/markdown"),
    ("Sponsor_Summary.md", "Executive sponsor-facing findings and next steps", "text/markdown"),
    ("Decision_Note.md", "Model selection, 8% queue logic, and risk limitations", "text/markdown"),
    ("Model_Evidence.md", "Complete audit of shapes, metrics, and confusion matrices", "text/markdown"),
]

if not DELIVERABLES_DIR.exists():
    st.error(f"Deliverables folder not found at `{DELIVERABLES_DIR}`.")
    st.stop()

st.markdown('<div class="section-title">Deliverables Inventory</div>', unsafe_allow_html=True)

cols = st.columns(len(DELIVERABLE_FILES))
for col, (fname, desc, mime) in zip(cols, DELIVERABLE_FILES):
    fpath = DELIVERABLES_DIR / fname
    with col:
        if fpath.exists():
            size_kb = fpath.stat().st_size / 1024.0
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Available</div>
                    <div style="font-weight:700; font-size:0.95rem; color:#0F172A; word-break:break-word;">{fname}</div>
                    <div class="kpi-sub">{desc} ({size_kb:.1f} KB)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.download_button(
                label=f"Download {fname}",
                data=fpath.read_bytes(),
                file_name=fname,
                mime=mime,
                width="stretch",
            )
        else:
            st.error(f"Missing: `{fname}`")

st.markdown('<div class="section-title">Document Preview</div>', unsafe_allow_html=True)
tabs = st.tabs([item[0] for item in DELIVERABLE_FILES])

for tab, (fname, _, _) in zip(tabs, DELIVERABLE_FILES):
    fpath = DELIVERABLES_DIR / fname
    with tab:
        if fpath.exists():
            content = fpath.read_text(encoding="utf-8")
            if fname.endswith(".txt"):
                st.code(content, language="text")
            else:
                st.markdown(content)
        else:
            st.warning(f"File `{fname}` was not found in `{DELIVERABLES_DIR}`.")
