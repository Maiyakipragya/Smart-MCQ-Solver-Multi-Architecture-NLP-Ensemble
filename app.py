import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMultipleChoice

st.set_page_config(page_title="Smart MCQ Solver", page_icon="🧠", layout="centered")

MODEL_DIR = "model"
OPTIONS = ["A", "B", "C", "D", "E"]

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForMultipleChoice.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

st.title("🧠 Smart MCQ Solver")
st.write(
    "Fine-tuned DeBERTa-v3-large multiple-choice model, trained for the "
    "Smart MCQ Solver Challenge. Enter a question and its five options to "
    "get the model's top-3 ranked predictions."
)

with st.form("mcq_form"):
    prompt = st.text_area("Question", height=100, placeholder="Type the question here...")
    col1, col2 = st.columns(2)
    with col1:
        opt_a = st.text_input("Option A")
        opt_c = st.text_input("Option C")
        opt_e = st.text_input("Option E")
    with col2:
        opt_b = st.text_input("Option B")
        opt_d = st.text_input("Option D")
    submitted = st.form_submit_button("Predict")

if submitted:
    options_text = [opt_a, opt_b, opt_c, opt_d, opt_e]
    if not prompt.strip() or any(not o.strip() for o in options_text):
        st.warning("Please fill in the question and all five options.")
    else:
        firsts = [prompt] * 5
        seconds = options_text
        enc = tokenizer(firsts, seconds, truncation=True, max_length=256, padding=True, return_tensors="pt")
        enc = {k: v.unsqueeze(0) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits.float()
        probs = F.softmax(logits, dim=1).squeeze(0).tolist()

        ranked = sorted(zip(OPTIONS, probs), key=lambda x: -x[1])

        st.subheader("Top 3 predictions")
        top3 = ranked[:3]
        st.success(" ".join(f"{o}" for o, _ in top3))

        st.subheader("Full ranking with confidence")
        for opt, p in ranked:
            st.write(f"**{opt}**: {options_text[OPTIONS.index(opt)]}")
            st.progress(min(max(p, 0.0), 1.0), text=f"{p*100:.1f}%")

st.markdown("---")
st.caption(
    "Model: microsoft/deberta-v3-large (fp16, compressed for lighter deployment) "
    "fine-tuned with a multiple-choice head. Trained on the Smart MCQ Solver "
    "Challenge dataset (2000 questions, 5 options each). "
    "Part of the DL & GenAI Project (25f1000347)."
)
