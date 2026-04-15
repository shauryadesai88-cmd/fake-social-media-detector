import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model

# --- Configuration and Model Loading ---

@st.cache_resource
def load_detection_model():
    """Loads the pre-trained Keras model and handles loading errors."""
    try:
        model = load_model("fake_real_profile_model.h5")
        return model
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        st.error("Please ensure 'fake_real_profile_model.h5' is in the same directory.")
        st.stop()

# Load the model once
model = load_detection_model()

# --- Preprocessing & Prediction Function ---

def predict_fake_profile(input_data_df, model):
    """
    Preprocesses the input and gets the prediction from the Keras model.
    """
    # NOTE: This language mapping must align with how your model was trained.
    # We use a simple integer mapping here.
    lang_mapping = {
        'English (en)': 0,
        'Spanish (es)': 1,
        'French (fr)': 2,
        'Other': 3,
    }
    
    # Get the language code
    input_lang_code = lang_mapping.get(input_data_df['lang_input'].iloc[0], 0)
    
    # Feature order for the model (must match your training order):
    # "statuses_count", "followers_count", "friends_count", "favourites_count", 
    # "listed_count", "geo_enabled", "profile_use_background_image", "lang" (code)
    features = [
        input_data_df['statuses_count'].iloc[0], 
        input_data_df['followers_count'].iloc[0], 
        input_data_df['friends_count'].iloc[0],
        input_data_df['favourites_count'].iloc[0], 
        input_data_df['listed_count'].iloc[0], 
        input_data_df['geo_enabled'].iloc[0],
        input_data_df['profile_use_background_image'].iloc[0], 
        input_lang_code 
    ]
    
    # Prepare the input array for the Keras model
    final_input = np.array(features).reshape(1, -1)
    
    # Get the prediction (probability)
    prediction_prob = model.predict(final_input, verbose=0)[0][0]
    
    # Determine the final class (1 for Fake, 0 for Real)
    prediction_class = 1 if prediction_prob >= 0.5 else 0
    
    return prediction_class, prediction_prob

# =======================================================
#               STREAMLIT UI LAYOUT
# =======================================================

st.set_page_config(page_title="Fake Profile Detector", layout="wide", initial_sidebar_state="auto")

st.title("🕵️ Social Media Profile Analyzer")
st.markdown("### Use the interactive inputs to assess the authenticity of a profile.")

# --- SIDEBAR FOR INFO ---
with st.sidebar:
    st.header("About This Tool")
    st.info("This application uses a trained **Artificial Neural Network (ANN)** model to predict profile authenticity based on 8 key social and activity metrics.")
    st.header("Key Indicators")
    st.markdown("""
    * **High Fake Risk:** Often indicated by very high *Following* vs. low *Followers*, zero *Listed Count*, and low *Posts Count*.
    * **Low Fake Risk:** Typically indicated by a balanced profile with higher *Followers* and consistent activity.
    """)
    st.write("---")
    st.caption("Model Version 1.0 | Built with Streamlit & Keras")

# --- INPUT WIDGETS (Defined before the form to retrieve their current values) ---

# Binary/Boolean Features Mapping
geo_enabled_map = {"Yes": 1, "No": 0}
bg_image_map = {"Yes": 1, "No": 0}

tab_social, tab_activity, tab_settings = st.tabs(["👥 Social Metrics", "📈 Activity Metrics", "⚙️ Profile Settings"])

with tab_social:
    st.subheader("Social Interaction and Influence")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        followers_count = st.number_input("Followers Count", min_value=0, value=250, help="Number of users following this account.")
    with col_f2:
        friends_count = st.number_input("Following Count (Friends)", min_value=0, value=300, help="Number of accounts this user is following.")
    
    st.markdown("""
    <div style='background-color:#fff3cd; color:#856404; padding: 10px; border-radius: 5px;'>
    💡 **Quick Tip:** High imbalance (many more *Following* than *Followers*) is a common red flag.
    </div>
    """, unsafe_allow_html=True)

with tab_activity:
    st.subheader("Profile Activity and Content")
    col_a1, col_a2, col_a3 = st.columns(3)
    with col_a1:
        statuses_count = st.number_input("Total Posts/Statuses Count", min_value=0, value=50, help="Total number of posts made by the user.")
    with col_a2:
        favourites_count = st.number_input("Favourites/Likes Count", min_value=0, value=150, help="Total number of posts the user has liked/favorited.")
    with col_a3:
        listed_count = st.number_input("Listed Count", min_value=0, value=1, help="Number of public lists the user is a member of. Zero is suspicious.")

with tab_settings:
    st.subheader("Technical and Account Flags")
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        geo_enabled_input = st.selectbox("Geo-Tagging Enabled?", ["Yes", "No"], help="Is location data enabled for posts?")
    with col_t2:
        bg_image_input = st.selectbox("Uses Background Image?", ["Yes", "No"], help="Does the profile use a custom background theme/image?")
    with col_t3:
        lang_input = st.selectbox("Profile Language", ['English (en)', 'Spanish (es)', 'French (fr)', 'Other'], help="Primary language set for the profile.")


st.divider()

# ----------------- PREDICTION BUTTON AND LOGIC (Inside st.form for robustness) -----------------

with st.form(key='prediction_form'):
    st.markdown("### Step 2: Run Analysis")
    
    # We remove the checkbox and rely solely on the button for a cleaner interaction.
    analyze_button = st.form_submit_button("🚨 Analyze Profile", type="primary")

    if analyze_button:
        
        # 1. Collect all inputs (values are automatically retrieved when the form submits)
        input_data = {
            'statuses_count': [statuses_count],
            'followers_count': [followers_count],
            'friends_count': [friends_count],
            'favourites_count': [favourites_count],
            'listed_count': [listed_count],
            'geo_enabled': [geo_enabled_map[geo_enabled_input]],
            'profile_use_background_image': [bg_image_map[bg_image_input]],
            'lang_input': [lang_input] 
        }
        
        input_df = pd.DataFrame(input_data)
        
        # 2. Get the prediction and probability
        with st.spinner('⏳ Running Neural Network Model...'):
            prediction_class, prediction_prob = predict_fake_profile(input_df, model)
        
        # 3. Display the result
        st.divider()
        st.markdown("## Prediction Result")
        
        probability_percent = f"{prediction_prob * 100:.2f}%"

        if prediction_class == 1:
            # FAKE Result
            st.error(f"❌ **ALERT!** This profile is classified as **FAKE**.")
            st.balloons() # Interactive effect
            
            col_metric_1, col_metric_2 = st.columns(2)
            with col_metric_1:
                st.metric("Fake Profile Probability", probability_percent, delta="High Risk")
            with col_metric_2:
                st.metric("Real Profile Probability", f"{(1 - prediction_prob) * 100:.2f}%", delta_color="inverse")
                
            st.warning("⚠️ **Interpretation:** The model has high confidence (over 50%) that this profile exhibits patterns associated with bots or fraudulent accounts.")
            
        else:
            # REAL Result
            st.success(f"✅ **GOOD!** This profile is classified as **REAL**.")
            
            col_metric_1, col_metric_2 = st.columns(2)
            with col_metric_1:
                real_prob_percent = f"{(1 - prediction_prob) * 100:.2f}%"
                st.metric("Real Profile Probability", real_prob_percent, delta="Low Risk")
            with col_metric_2:
                st.metric("Fake Profile Probability", probability_percent, delta_color="inverse")
                
            st.info("ℹ️ **Interpretation:** The profile metrics are consistent with a genuine, human-operated account.")