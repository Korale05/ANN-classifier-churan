import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pickle
import pandas as pd
from tensorflow.keras.models import load_model

    
#Load the tranided model
model = tf.keras.models.load_model('model.keras')

##load the encode and scaler
with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)
with open('one_hot_encoder_geo.pkl','rb') as file:
    one_hot_encoder_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)


def predict(input_data):
    input_df = pd.DataFrame(input_data)

    #Convert Gender using label encoder
    input_df['Gender'] = label_encoder_gender.transform(input_df['Gender']) 

    #Lable encoder the geographical data
    geo_encoder = one_hot_encoder_geo.transform(input_df[['Geography']])
    geography_name = one_hot_encoder_geo.get_feature_names_out(['Geography'])
    geo_encoder_df = pd.DataFrame(geo_encoder.toarray(),columns=geography_name)
    input_df = pd.concat([input_df.drop('Geography',axis=1),geo_encoder_df],axis=1)

    #Scaler 
    input_df = scaler.transform(input_df)

    prediction = model.predict(input_df)
    return prediction


## Streamlit app
st.title("Customer Chirn Prediction")

#User input
geography = st.selectbox('Geography',one_hot_encoder_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
age = st.slider('Age',18,92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salery = st.number_input('Estimated Salery')
tenure = st.slider('Tenure',0,10)
num_of_Products = st.slider('Number of Products',1,4)
has_cr_card = st.selectbox("Has Credit card",[0,1])
is_activa_member = st.selectbox("Is Active Member",[0,1])


#Prepare the input data

input_data = {
    'CreditScore': [credit_score],
    'Geography': [geography] ,
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_Products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_activa_member],
    'EstimatedSalary': [estimated_salery]
    }


#Prediction Churan
prediction = predict(input_data)
prediction_prob = prediction[0][0]


st.write("Churan Probablity : ",prediction_prob)
if prediction_prob > 0.5:
    st.write("the customer is likely to churn.")
else : 
    st.write("The customer is not likely to churn.")
