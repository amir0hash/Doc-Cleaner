import streamlit as st
from utils import main

st.set_page_config(page_title="Document Cleaner", layout="wide")
st.title("📄 Document Cleaner")


process_stat = None
# upload section
uploaded_image = st.file_uploader("Select your image:", type=["jpg", "jpeg", "png"])



col1, col2, col3 = st.columns([3,1,3])

with col1:
    # showing uploaded image
    st.header("Input")
    if uploaded_image is not None:
        st.image(uploaded_image)

with col2:
    # button for running process
    run_process = st.button('Clean',key=None, help=None, on_click=None, icon=None, disabled=False)

with col3:
    st.header("Output")
    # if user upload image & click button:
    if uploaded_image is not None and run_process:
        process_stat, warpedImage, stackedImage = main(uploaded_image)
        if process_stat is True:
            st.image(warpedImage)
        else:
            st.write('failed to finding page!')
            st.write('Notice:please upload a paper with more contrast between Doc & background')
        

if process_stat:
    st.image(stackedImage)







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