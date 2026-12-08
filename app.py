left, right = st.columns(2, gap="large")

with left:
    with st.container():
        st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<p class="card-title">01 &nbsp; Upload your resume</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a resume file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            help="Supported formats: PDF, DOCX and TXT.",
        )
        st.markdown('<p class="card-note">Supported formats: PDF, DOCX and TXT. Use a text-based PDF for best results.</p>', unsafe_allow_html=True)
        show_matches = st.toggle("Show top category matches", value=True)
        show_preview = st.toggle("Show extracted resume text", value=False)

resume_text = ""
if uploaded_file is not None:
    try:
        with st.spinner("Extracting resume text..."):
            resume_text = extract_text(uploaded_file)
    except Exception as exc:
        st.error(f"Unable to read this file: {exc}")

with right:
    with st.container():
        st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<p class="card-title">02 &nbsp; Classification result</p>', unsafe_allow_html=True)

        if uploaded_file is None:
            st.markdown('<div class="empty">Your predicted job category will appear here after you upload a resume.</div>', unsafe_allow_html=True)
        elif not resume_text.strip():
            st.warning("No readable text was found. If this is a scanned PDF, try a text-based PDF or DOCX file.")
        else:
            try:
                with st.spinner("Analysing resume..."):
                    predicted_category = str(model.predict([resume_text])[0])
                    matches, score_label = get_top_matches(model, resume_text)

                result_html = (
                    '<span class="pill">Predicted job category</span>'
                    f'<div class="result-category">{html.escape(predicted_category)}</div>'
                )

                if matches:
                    result_html += f'<div class="result-conf">{html.escape(score_label)}: <b>{matches[0][1] * 100:.1f}%</b></div>'
                    if show_matches:
                        for index, (category, score) in enumerate(matches):
                            bar_class = "" if index == 0 else " dim"
                            result_html += (
                                f'<div class="conf-row"><span>{html.escape(category)}</span>'
                                f'<span>{score * 100:.1f}%</span></div>'
                                f'<div class="bar{bar_class}"><div style="width:{score * 100:.1f}%"></div></div>'
                            )
                elif show_matches:
                    result_html += '<div class="result-conf">The selected model does not provide category scores.</div>'

                extension = uploaded_file.name.rsplit(".", 1)[-1].upper()
                result_html += (
                    '<div class="stats">'
                    f'<div class="stat"><b>{len(resume_text.split()):,}</b><span>Words extracted</span></div>'
                    f'<div class="stat"><b>{extension}</b><span>File format</span></div>'
                    '</div>'
                )
                st.markdown(result_html, unsafe_allow_html=True)
            except Exception as exc:
                st.error("Classification failed. Please check that the deployed model matches the preprocessing functions in this app.")
                st.exception(exc)

if uploaded_file is not None and resume_text.strip() and show_preview:
    with st.expander("Preview extracted resume text", expanded=True):
        st.text(resume_text[:3000] + ("..." if len(resume_text) > 3000 else ""))

st.markdown(
    """
    <div class="info-grid">
        <div class="info-item"><b>01 &nbsp; Read</b><span>Extracts text from PDF, Word and plain-text resumes.</span></div>
        <div class="info-item"><b>02 &nbsp; Process</b><span>Applies the same text-cleaning steps used by the trained NLP pipeline.</span></div>
        <div class="info-item"><b>03 &nbsp; Classify</b><span>Predicts the resume category using your trained machine-learning model.</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Resume classification is an automated prediction and should be reviewed by a human before making hiring decisions.")
