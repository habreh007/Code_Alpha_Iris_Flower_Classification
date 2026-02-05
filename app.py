import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Set page configuration
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 0.5rem;
        border-radius: 10px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)


# Load the trained model and label encoder
@st.cache_resource
def load_models():
    try:
        model = joblib.load('iris_logistic_regression_model.pkl')
        label_encoder = joblib.load('iris_label_encoder.pkl')
        return model, label_encoder
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info(
            "Please ensure 'iris_logistic_regression_model.pkl' and 'iris_label_encoder.pkl' are in the same directory as app.py")
        return None, None


# Load models
model, label_encoder = load_models()

# App title and description
st.title("🌸 Iris Flower Species Classifier")
st.markdown("""
This application uses a **Logistic Regression** model to predict the species of an Iris flower 
based on its physical measurements. The model was trained on the classic Iris dataset and 
achieves ~96-97% accuracy.
""")

# Sidebar for information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    ### Iris Species
    - 🔴 **Iris-setosa**
    - 🟢 **Iris-versicolor**
    - 🔵 **Iris-virginica**

    ### Model Information
    - **Algorithm**: Logistic Regression
    - **Accuracy**: ~96-97%
    - **Features**: 4 measurements
    - **Classes**: 3 species
    """)

    st.header("📊 Feature Ranges")
    st.markdown("""
    **Typical Ranges:**
    - Sepal Length: 4.3 - 7.9 cm
    - Sepal Width: 2.0 - 4.4 cm
    - Petal Length: 1.0 - 6.9 cm
    - Petal Width: 0.1 - 2.5 cm
    """)

# Main content
if model is not None and label_encoder is not None:

    # Create tabs for different input methods
    tab1, tab2, tab3 = st.tabs(["🎯 Manual Input", "📝 Batch Prediction", "📈 Model Info"])

    with tab1:
        st.header("Enter Flower Measurements")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Sepal Measurements")
            sepal_length = st.slider(
                "Sepal Length (cm)",
                min_value=4.0,
                max_value=8.0,
                value=5.8,
                step=0.1,
                help="Length of the sepal in centimeters"
            )
            sepal_width = st.slider(
                "Sepal Width (cm)",
                min_value=2.0,
                max_value=4.5,
                value=3.0,
                step=0.1,
                help="Width of the sepal in centimeters"
            )

        with col2:
            st.subheader("Petal Measurements")
            petal_length = st.slider(
                "Petal Length (cm)",
                min_value=1.0,
                max_value=7.0,
                value=4.0,
                step=0.1,
                help="Length of the petal in centimeters"
            )
            petal_width = st.slider(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=2.5,
                value=1.2,
                step=0.1,
                help="Width of the petal in centimeters"
            )

        # Display input summary
        st.subheader("📋 Input Summary")
        input_df = pd.DataFrame({
            'Feature': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
            'Value (cm)': [sepal_length, sepal_width, petal_length, petal_width]
        })
        st.table(input_df)

        # Predict button
        if st.button("🔮 Predict Species", type="primary"):
            # Prepare input data
            input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

            # Make prediction
            prediction = model.predict(input_data)
            prediction_proba = model.predict_proba(input_data)

            # Decode prediction
            predicted_species = label_encoder.inverse_transform(prediction)[0]

            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Results")

            # Main prediction
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                <div class="prediction-box" style="text-align: center;">
                    <h2>Predicted Species</h2>
                    <h1 style="color: #4CAF50;">{predicted_species}</h1>
                </div>
                """, unsafe_allow_html=True)

            # Probability distribution
            st.subheader("📊 Confidence Scores")

            # Create probability dataframe
            prob_df = pd.DataFrame({
                'Species': label_encoder.classes_,
                'Probability': prediction_proba[0] * 100
            }).sort_values('Probability', ascending=False)

            # Display probabilities as bar chart
            fig = px.bar(
                prob_df,
                x='Species',
                y='Probability',
                color='Probability',
                color_continuous_scale='Greens',
                text=prob_df['Probability'].apply(lambda x: f'{x:.2f}%')
            )
            fig.update_layout(
                showlegend=False,
                xaxis_title="Species",
                yaxis_title="Confidence (%)",
                height=400
            )
            fig.update_traces(textposition='outside')
            st.plotly_chart(fig, use_container_width=True)

            # Detailed probabilities
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with tab2:
        st.header("Batch Prediction")
        st.markdown("Upload a CSV file with multiple flower measurements for batch prediction.")

        # Sample CSV format
        with st.expander("📄 View CSV Format Example"):
            sample_data = pd.DataFrame({
                'sepal_length': [5.1, 6.2, 7.3],
                'sepal_width': [3.5, 2.9, 2.9],
                'petal_length': [1.4, 4.3, 6.3],
                'petal_width': [0.2, 1.3, 1.8]
            })
            st.dataframe(sample_data)
            st.download_button(
                label="Download Sample CSV",
                data=sample_data.to_csv(index=False),
                file_name="iris_sample.csv",
                mime="text/csv"
            )

        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded_file is not None:
            try:
                # Read CSV
                batch_df = pd.read_csv(uploaded_file)
                st.subheader("📊 Uploaded Data")
                st.dataframe(batch_df.head(), use_container_width=True)

                if st.button("🔮 Predict All", type="primary"):
                    # Ensure correct column order
                    feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

                    if all(col in batch_df.columns for col in feature_columns):
                        X_batch = batch_df[feature_columns].values

                        # Make predictions
                        predictions = model.predict(X_batch)
                        probabilities = model.predict_proba(X_batch)

                        # Decode predictions
                        predicted_species = label_encoder.inverse_transform(predictions)

                        # Add results to dataframe
                        results_df = batch_df.copy()
                        results_df['Predicted_Species'] = predicted_species
                        results_df['Confidence'] = probabilities.max(axis=1) * 100

                        st.subheader("✅ Prediction Results")
                        st.dataframe(results_df, use_container_width=True)

                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv,
                            file_name="iris_predictions.csv",
                            mime="text/csv"
                        )

                        # Summary statistics
                        st.subheader("📈 Prediction Summary")
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric("Total Predictions", len(results_df))
                        with col2:
                            st.metric("Average Confidence", f"{results_df['Confidence'].mean():.2f}%")
                        with col3:
                            st.metric("Species Count", results_df['Predicted_Species'].nunique())

                        # Species distribution
                        species_counts = results_df['Predicted_Species'].value_counts()
                        fig = px.pie(
                            values=species_counts.values,
                            names=species_counts.index,
                            title="Species Distribution"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    else:
                        st.error(f"CSV must contain columns: {', '.join(feature_columns)}")
            except Exception as e:
                st.error(f"Error processing file: {e}")

    with tab3:
        st.header("📈 Model Information")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Model Details")
            st.markdown("""
            - **Algorithm**: Logistic Regression (Multi-class)
            - **Training Dataset**: Iris Dataset (150 samples)
            - **Features**: 4 numerical measurements
            - **Target Classes**: 3 species
            - **Performance**: ~96-97% accuracy

            ### Features Used:
            1. **Sepal Length**: Length of the sepal
            2. **Sepal Width**: Width of the sepal
            3. **Petal Length**: Length of the petal
            4. **Petal Width**: Width of the petal
            """)

        with col2:
            st.subheader("Model Performance")
            st.markdown("""
            The model demonstrates excellent performance:

            - ✅ High accuracy across all classes
            - ✅ Strong precision and recall
            - ✅ Minimal misclassification
            - ✅ Well-balanced F1-scores

            ### Evaluation Metrics:
            - **Accuracy**: ~96-97%
            - **Precision**: High across all classes
            - **Recall**: Excellent class detection
            - **F1-Score**: Balanced performance
            """)

        st.subheader("🌸 About the Iris Dataset")
        st.markdown("""
        The Iris dataset is a classic dataset in machine learning, introduced by 
        British statistician and biologist Ronald Fisher in 1936. It contains 
        measurements from 150 iris flowers from three different species.

        This dataset is widely used for:
        - Testing classification algorithms
        - Educational purposes in machine learning
        - Demonstrating supervised learning concepts
        - Evaluating model performance
        """)

else:
    st.error("⚠️ Models could not be loaded. Please ensure the following files are present:")
    st.code("""
    - iris_logistic_regression_model.pkl
    - iris_label_encoder.pkl
    """)
    st.info("These files should be in the same directory as app.py")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>Iris Flower Classifier | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)