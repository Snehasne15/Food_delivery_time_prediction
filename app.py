import pickle
import streamlit as st
import pandas as pd
import seaborn as sns
import numpy as np

from sklearn.preprocessing import StandardScaler

#load model
model=pickle.load(open('lr_model.pkl','rb'))



#title for app
st.title("Food Delivery time Prediction App")


#create input features
distancekm = st.number_input("Distance_km", min_value=0.0,max_value=19.0,value=5.0)
trafficlevel= st.selectbox("Traffic_Level",('Low','Medium','High'))
preparationtime=st.number_input("Preparation_Time_min	",min_value=5.0,max_value=29.0,value=5.0)
courierexp=st.number_input("Courier_Experience_yrs",min_value=0.0,max_value=9.0,value=2.0)
vehicletype=st.selectbox("VEHICLE_Type",('Scooter','Bike','Car'))
weather=st.selectbox("WEATHER",('Windy','Clear','Foggy','Rainy','Snowy'))
timeofday=st.selectbox("TIME_of_Day",('Afternoon','Evening','Night','Morning'))



# Encoding techniques
# Traffic_Level
traffic_level_dict = {'Low':0,'Medium':1,'High':2}
Traffic_Level = traffic_level_dict[trafficlevel]

# Weather
weather_dict = {'Clear':0,'Windy':1,'Foggy':2,'Rainy':3,'Snowy':4}
WEATHER = weather_dict[weather]


# Vehicle_Type
vehicle_type_dict = {'Scooter':0,'Bike':1,'Car':2}
VEHICLE_Type = vehicle_type_dict[vehicletype]

#Time_of_Day
time_of_day_dict = {'Afternoon':1,'Evening':3,'Night':0,'Morning':2}
TIME_of_Day = time_of_day_dict[timeofday]


#create dataframe
input_features = pd.DataFrame(
    {
        'Distance_km':[distancekm],
        'Traffic_Level':[Traffic_Level],
        'Preparation_Time_min':[preparationtime],
        'Courier_Experience_yrs':[courierexp],
        'VEHICLE_Type':[VEHICLE_Type],
        'WEATHER':[WEATHER],
        'TIME_of_Day':[TIME_of_Day]
        }
)

#Standardscaler
scaler = StandardScaler()
input_features[['Distance_km','Preparation_Time_min','Courier_Experience_yrs']]=scaler.fit_transform(input_features[['Distance_km','Preparation_Time_min','Courier_Experience_yrs']])


  # prediction
if st.button("Predict"):
    prediction = model.predict(input_features)
    output = round(prediction[0], 2)
    st.success(f"Estimated Delivery Time: {output} minutes")
    