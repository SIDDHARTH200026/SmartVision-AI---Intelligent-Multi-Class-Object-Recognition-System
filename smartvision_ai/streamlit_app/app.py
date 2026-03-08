import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.set_page_config(layout="wide")

m=YOLO("models/yolo.pt")

f=st.file_uploader("image",type=["jpg","png","jpeg"])

if f:
    img=Image.open(f)
    st.image(img)
    arr=np.array(img)
    r=m(arr)
    out=r[0].plot()
    st.image(out)