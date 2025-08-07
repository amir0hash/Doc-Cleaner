import streamlit as st
from utilsCopy import main

st.set_page_config(page_title="Document Cleaner", layout="wide")
st.title("📄 Document Cleaner")




uploaded_image = st.file_uploader("Select your image:", type=["jpg", "jpeg", "png"])



col1, col2, col3 = st.columns([3,1,3])

with col1:
    st.header("Input")
    if uploaded_image is not None:
        st.image(uploaded_image)

with col2:
    run_process = st.button('Clean',key=None, help=None, on_click=None, icon=None, disabled=False)

with col3:
    st.header("Output")
    if uploaded_image is not None and run_process:
        warpedImage, stackedImage = main(uploaded_image)
        st.image(warpedImage)









# cole1, cole2, cole3, cole4 = st.columns(4)
# if uploaded_image is not None and run_process:
#     gray, gaussianBlur, cannyEdge, contours = process_image(uploaded_image)
#     with cole1:
#         st.write("gray Scale:")
#         st.image(gray)

#     with cole2:
#         st.write("Gaussian Blur:")
#         st.image(gaussianBlur)

#     with cole3:
#         st.write("Canny Edge:")
#         st.image(cannyEdge)
#     with cole4:
#         st.write("contours:")
#         st.image(contours)