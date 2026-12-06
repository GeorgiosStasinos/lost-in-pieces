"""Optional interactive demonstration: python -m streamlit run app.py"""
import streamlit as st
from PIL import Image
from main import ROOT, run, step_image, marked_image
from puzzle import render

st.title("Simple image jigsaw")
sample = st.selectbox("Sample image", ["astronaut", "coffee", "chelsea"])
upload = st.file_uploader("Or upload an image", type=["png", "jpg", "jpeg"])
grid = st.selectbox("Grid size", [2, 3, 4], index=1)
mode = st.selectbox("Features", ["classical", "color", "deep", "combined"])
seed = st.number_input("Shuffle seed", min_value=0, max_value=100000, value=0)
rotations = st.checkbox("Rotate pieces", value=True)
if st.button("Solve"):
    try:
        with st.spinner("Comparing pieces and building the puzzle..."):
            with Image.open(upload if upload else ROOT/"data"/(sample+".png")) as image:
                st.session_state["result"] = run(image, grid, seed, mode, rotations)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))

if "result" in st.session_state:
    result = st.session_state["result"]
    st.caption(f"Last completed run: {result['grid']}x{result['grid']}, {result['mode']}, seed {result['seed']}")
    left, right = st.columns(2)
    left.image(result["truth"]["image"], caption="Reference (evaluation only)")
    right.image(render(result["layout"], result["states"], result["grid"]), caption="Solver output")
    st.write("Accuracy (strict = as returned; aligned = after rotating the whole puzzle for evaluation):")
    table = []
    for name in result["metrics"]["strict"]:
        table.append({"Metric": name, "Strict": result["metrics"]["strict"][name],
                      "Aligned": result["metrics"]["aligned"][name]})
    st.dataframe(table, hide_index=True)
    st.caption("Scores range from 0 to 1. Alignment uses the answers only after solving.")
    count = st.slider("Pieces placed in the winning greedy attempt", 1, result["grid"]**2, 1)
    st.image(step_image(result, count))
    st.image(marked_image(result), caption="After evaluation alignment: green = correct position and rotation; red = error")
