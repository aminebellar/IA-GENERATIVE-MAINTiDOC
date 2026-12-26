import os, requests, streamlit as st
from urllib.parse import quote
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("API_URL", "http://127.0.0.1:8000")
MAX_UPLOAD_SIZE_MB = 25
TOKENS = {"technicien": os.getenv("TOKEN_TECHNICIEN", ""),
          "responsable": os.getenv("TOKEN_RESPONSABLE", "")}

st.set_page_config(page_title="MAINTiDOC", page_icon="🛠️")
st.title("MAINTiDOC")
st.caption("Assistant documentaire pour la maintenance : réponses sourcées uniquement.")

role = st.sidebar.selectbox("Profil de démonstration", list(TOKENS))
st.sidebar.caption("Les documents accessibles dépendent du profil choisi.")

with st.expander("Ajouter un PDF au RAG"):
    st.caption(
        f"Le PDF sera indexé pour le profil « {role} » uniquement. "
        f"Taille maximale : {MAX_UPLOAD_SIZE_MB} Mo."
    )
    uploaded_pdf = st.file_uploader(
        "Choisir un document PDF", type=["pdf"], max_upload_size=MAX_UPLOAD_SIZE_MB
    )
    if uploaded_pdf and st.button("Indexer le PDF", type="primary"):
        with st.spinner("Extraction du texte et indexation du PDF..."):
            try:
                response = requests.post(
                    f"{API}/documents",
                    files={
                        "file": (
                            uploaded_pdf.name,
                            uploaded_pdf.getvalue(),
                            "application/pdf",
                        )
                    },
                    headers={"Authorization": f"Bearer {TOKENS[role]}"},
                    timeout=300,
                )
            except requests.RequestException as e:
                st.error(f"API injoignable : {e}")
                st.stop()
        if response.status_code not in (200, 201):
            st.error(f"Erreur {response.status_code} : {response.text}")
        else:
            result = response.json()
            st.success(
                f"PDF indexé : {result['document_id']} "
                f"({result['indexed_passages']} passages, "
                f"{result.get('indexed_figures', 0)} figures)."
            )

examples = [
    "Quels sont les points clés de ce document ?",
    "Quelles sont les étapes à suivre décrites dans le document ?",
    "Quelles précautions ou consignes de sécurité sont mentionnées ?",
    "Sur quelles pages trouver les informations sur un sujet précis ?",
]

if "question" not in st.session_state:
    st.session_state["question"] = ""

st.markdown("**Exemples de questions**")
example_columns = st.columns(2)
for index, example in enumerate(examples):
    example_columns[index % 2].button(
        example,
        key=f"example_{index}",
        on_click=lambda value=example: st.session_state.update({"question": value}),
        use_container_width=True,
    )

question = st.text_area("Votre question technique", height=100, key="question")
photo = st.file_uploader("Photo de l'équipement (facultative)", type=["jpg", "jpeg", "png"])
if photo:
    st.image(photo, width=240)

if st.button("Envoyer", type="primary") and (question.strip() or photo):
    headers = {"Authorization": f"Bearer {TOKENS[role]}"}
    with st.spinner("Analyse de la photo, recherche des sources et génération..."
                    if photo else "Recherche des sources et génération de la réponse..."):
        try:
            if photo:
                r = requests.post(f"{API}/analyze", headers=headers, timeout=300,
                                  data={"question": question.strip()},
                                  files={"file": (photo.name, photo.getvalue(), photo.type)})
            else:
                r = requests.post(f"{API}/ask", json={"question": question},
                                  headers=headers, timeout=300)
        except requests.RequestException as e:
            st.error(f"API injoignable : {e}")
            st.stop()
    if r.status_code != 200:
        st.error(f"Erreur {r.status_code} : {r.text}")
        st.stop()

    data = r.json()
    status = data["status"]
    if status == "answered":
        st.success("Réponse sourcée")
        st.markdown(data["answer"].replace("\n", "\n\n"))
    elif status == "needs_clarification":
        st.info(data.get("clarification_question", "Une précision est nécessaire."))
    else:
        st.warning(data["answer"])

    if data.get("observation"):
        with st.expander("Ce que le modèle de vision a observé (non sourcé)", expanded=True):
            st.markdown(data["observation"].replace("\n", "  \n"))
    if data.get("uncertainties"):
        st.markdown("**Incertitudes**")
        for u in data["uncertainties"]:
            st.markdown(f"- {u}")

    if data.get("citations"):
        with st.expander(f"Sources ({len(data['citations'])})", expanded=True):
            for c in data["citations"]:
                kind = " (figure)" if c.get("kind") == "figure" else ""
                st.markdown(f"**[{c['ref']}]** ({c['kind']}) {c['document_id']}, page {c['page']}  \n"
                            f"`{c['element_id']}`")

    if data.get("figures"):
        st.markdown("**Figures**")
        columns = st.columns(2)
        for index, fig in enumerate(data["figures"]):
            # l'image passe par l'API, qui revérifie les droits du profil
            try:
                img = requests.get(f"{API}/figures/{quote(fig['element_id'], safe='')}",
                                   headers={"Authorization": f"Bearer {TOKENS[role]}"},
                                   timeout=30)
            except requests.RequestException:
                img = None
            label = fig.get("reason") or ("citée" if fig.get("cited") else "sur une page citée")
            caption = (f"{fig['caption'] or fig['element_id']} — "
                       f"{fig['document_id']}, p. {fig['page']} ({label})")
            if img is not None and img.status_code == 200:
                columns[index % 2].image(img.content, caption=caption)
            else:
                columns[index % 2].caption(f"{caption} : image indisponible")
    versions = f"Modèle : {data['model']} · prompt : {data['prompt_version']}"
    if data.get("vision_model"):
        versions += (f" · vision : {data['vision_model']} "
                     f"({data.get('vision_prompt_version', '')})")
    if data.get("reranker"):
        versions += f" · reranker : {data['reranker']}"
    st.caption(versions)
