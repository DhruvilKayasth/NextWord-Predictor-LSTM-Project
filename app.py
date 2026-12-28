import html
import json

import streamlit as st
import streamlit.components.v1 as components

from predictor import load_artifacts, predict_words, unknown_words

st.set_page_config(page_title="NextWord AI", page_icon="🧠", layout="centered")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700;800&family=Manrope:wght@400;500;700&display=swap');
:root{--ink:#0C2930;--coral:#FF7A66;--gold:#FFC857;--mint:#5EEAD4;--text:#F4FBF9;--mute:#9DBFBC;--line:rgba(94,234,212,.18)}
.stApp{background:radial-gradient(900px 520px at 8% 0%,rgba(94,234,212,.22),transparent 65%),
 radial-gradient(800px 520px at 100% 8%,rgba(255,122,102,.20),transparent 65%),
 radial-gradient(950px 650px at 0% 100%,rgba(94,234,212,.20),transparent 68%),
 radial-gradient(950px 650px at 100% 90%,rgba(255,160,100,.18),transparent 68%),
 var(--ink);background-attachment:fixed;font-family:Manrope,sans-serif}
.stTextArea [data-baseweb="textarea"],.stTextArea [data-baseweb="base-input"],.stTextArea textarea{background-color:#15373F}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:880px;padding-top:2.5rem}
.nav{display:flex;align-items:center;justify-content:space-between;padding-bottom:16px;border-bottom:1px solid var(--line)}
.logo{font:700 1.2rem Sora,sans-serif;color:var(--text);display:flex;gap:10px;align-items:center}
.logo span{display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--mint),#2BB8C9)}
.badge{color:var(--mint);border:1px solid var(--line);border-radius:99px;padding:5px 14px;font-size:.8rem;font-weight:700}
.hero{text-align:center;padding:52px 0 30px}
.hero h1{font:800 clamp(2.2rem,6vw,3.8rem)/1.12 Sora,sans-serif;letter-spacing:-.03em;padding:0;
 background:linear-gradient(100deg,var(--mint),var(--gold) 50%,var(--coral));-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.hero p{color:var(--mute);max-width:520px;margin:16px auto;font-size:1.05rem}
.chips i{font-style:normal;display:inline-block;margin:4px;padding:4px 14px;border-radius:99px;border:1px solid var(--line);color:var(--mute)}
.chips i:last-child{border:1px dashed var(--gold);color:var(--gold);animation:pulse 2s ease-in-out infinite}
@keyframes pulse{50%{opacity:.35}}
.st-key-composer{background:rgba(25,62,70,.6);backdrop-filter:blur(16px);border:1px solid var(--line);
 border-radius:24px;padding:26px;box-shadow:0 24px 60px rgba(0,0,0,.35)}
.stTextArea textarea{font-size:1.1rem;line-height:1.6;color:var(--text)}
.stButton button{border-radius:14px;min-height:3rem;font-weight:700;transition:transform .2s,box-shadow .2s}
.stButton button:hover{transform:translateY(-2px)}
.stButton button[kind="primary"]{background:linear-gradient(100deg,var(--coral),var(--gold));border:0;color:#24100C;box-shadow:0 8px 28px rgba(255,122,102,.35)}
.stButton button[kind="primary"]:hover{box-shadow:0 12px 38px rgba(255,160,90,.55);color:#24100C}
.count{color:var(--mute);font-size:.85rem;text-align:right}
.card{margin-top:22px;padding:28px;border-radius:24px;background:linear-gradient(160deg,rgba(94,234,212,.10),rgba(255,122,102,.08));border:1px solid var(--line)}
.card h3{font:700 .95rem Sora,sans-serif;color:var(--mute);padding:0;margin:0 0 6px}
.card p{margin:0 0 20px;color:var(--text);overflow-wrap:anywhere}
.card .full{font-size:1.45rem;line-height:2;margin:0}
mark{background:rgba(255,200,87,.16);color:var(--gold);border-bottom:2px solid var(--gold);border-radius:6px;padding:1px 6px;font-weight:700}
.info{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:18px;overflow:hidden;margin-top:46px}
.info div{background:var(--ink);padding:14px 16px;color:var(--mute);font-size:.8rem}
.info b{display:block;color:var(--text);font-size:.95rem}
.foot{text-align:center;color:var(--mute);font-size:.85rem;padding:34px 0 0}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading your LSTM model…")
def get_artifacts():
    return load_artifacts()


st.markdown("""<div class="nav"><div class="logo"><span>🧠</span>NextWord AI</div><div class="badge">LSTM Powered</div></div>
<div class="hero"><h1>Predict What Comes Next.</h1>
<p>Start a sentence and an LSTM neural network continues it, one word at a time.</p>
<div class="chips"><i>the</i><i>best</i><i>way</i><i>to</i><i>?</i></div></div>""", unsafe_allow_html=True)

try:
    model, tokenizer, max_len = get_artifacts()
except Exception as err:
    st.error(f"The model couldn't be loaded. {err}")
    st.stop()


def clear():
    st.session_state.text = ""
    st.session_state.pop("result", None)


def generate(variety=False):
    text = st.session_state.text.strip()
    st.session_state.pop("result", None)
    if not text:
        st.session_state.error = "Type a few words first."
        return
    try:
        words = predict_words(text, st.session_state.n_words, model, tokenizer, max_len, variety)
        st.session_state.result = (text, words, unknown_words(text, tokenizer))
    except Exception as err:
        st.session_state.error = str(err)


with st.container(key="composer"):
    text = st.text_area("Your text", key="text", height=140, max_chars=5000,
                        placeholder="Start typing something...")
    st.markdown(f'<div class="count">{len(text.split())} words. Press Ctrl+Enter to update.</div>',
                unsafe_allow_html=True)
    st.slider("Words to predict", 1, 20, 5, key="n_words")
    left, right = st.columns([3, 1])
    left.button("✨ Generate Predictions", type="primary", on_click=generate, use_container_width=True)
    right.button("Clear", on_click=clear, use_container_width=True)

if "error" in st.session_state:
    st.warning(st.session_state.pop("error"))

if "result" in st.session_state:
    original, words, unknown = st.session_state.result
    safe, added = html.escape(original), html.escape(" ".join(words))
    st.markdown(f'<div class="card"><h3>Your input</h3><p>{safe}</p><h3>Predicted continuation</h3>'
                f'<p><mark>{added}</mark></p><h3>Complete sentence</h3>'
                f'<p class="full">{safe} <mark>{added}</mark></p></div>', unsafe_allow_html=True)
    if unknown:
        st.caption("Ignored because the model doesn't know them: " + ", ".join(unknown[:10]))
    full = json.dumps(f"{original} {' '.join(words)}").replace("<", "\\u003c")
    a, b = st.columns(2)
    with a:
        button = f"""<button id="cp" style="width:100%;min-height:3rem;border-radius:14px;cursor:pointer;
font-weight:700;background:transparent;color:#5EEAD4;border:1px solid #5EEAD4">Copy Text</button>
<script>(()=>{{const b=document.getElementById("cp");b.onclick=()=>navigator.clipboard.writeText({full})
.then(()=>b.textContent="Copied").catch(()=>b.textContent="Copy failed, select the text above")}})()</script>"""
        try:
            st.html(button, unsafe_allow_javascript=True)
        except TypeError:  # older Streamlit versions
            components.html(f'<body style="margin:0;font-family:sans-serif">{button}</body>', height=52)
    b.button("Generate Again", on_click=generate, args=(True,), use_container_width=True,
             help="Picks from the top 5 likely words, so you get a new variation.")

st.markdown(f"""<div class="info"><div>Architecture<b>LSTM</b></div><div>Task<b>Next word prediction</b></div>
<div>Framework<b>TensorFlow / Keras</b></div><div>Model status<b>✅ Loaded</b></div>
<div>Tokenizer status<b>✅ {len(tokenizer.word_index):,} words</b></div></div>
<div class="foot">Powered by Deep Learning &amp; LSTM Neural Networks.</div>""", unsafe_allow_html=True)
