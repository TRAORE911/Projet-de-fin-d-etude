# -*- coding: utf-8 -*-
"""
Created on Sat Sep  7 11:37:52 2024

@author: HP
"""

import numpy as np
import pickle
import streamlit as st

loaded_model = pickle.load(open('C:/Users/HP/OneDrive/Bureau/deploying/trained_model.sav', 'rb'))


def diabetes_prediction(input_data):
    

    # Conversion en tableau NumPy
    input_data_as_numpy_array = np.asarray(input_data)

    # Reshape des données
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    # Prédiction
    prediction = loaded_model.predict(input_data_reshaped)
    print(prediction)

    # Affichage du résultat
    if prediction[0] == 0:
      return 'The person is not diabetic'
    else:
      return 'The person is  diabetic'
      
def main():
    st.title('Prediction du Diabète')

    # Entrées utilisateur
    st.write("Prédiction Model")
    Pregnancies = st.number_input('Number Pregnancies', step = 2)
    Glucose = st.number_input(" Glucose value", step = 2)
    BloodPressure = st.number_input('Blood Pressure value', step = 2)
    SkinThickness = st.number_input('Skin Thickness value')
    Insulin = st.number_input('Insulin Level')
    BMI = st.number_input('BMI value')
    DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree Function value')
    Age = st.number_input("Enter your Age", step = 2)

    diagnosis = ''
    
    # Bouton de prédiction
    if st.button('Predire'):
        diagnosis = diabetes_prediction([Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age])
        
    st.success(diagnosis)

if __name__ == '__main__':
    main()