import streamlit as st
import pickle
import pandas as pd

model = pickle.load(open('models/titanic.pkl', 'rb'))

sex_d = {0: 'Kobieta', 1: 'Mężczyzna'}
pclass_d = {1: 'Pierwsza', 2: 'Druga', 3: 'Trzecia'}
embarked_d = {
    'C': 'Cherbourg',
    'Q': 'Queenstown',
    'S': 'Southampton'
}


def main():
    st.set_page_config(page_title='Czy przeżyłbyś katastrofę "Titanica"?')

    overview = st.container()
    left, right = st.columns(2)
    prediction = st.container()

    st.image(
        'https://media1.popsugar-assets.com/files/thumbor/7CwCuGAKxTrQ4wPyOBpKjSsd1JI/fit-in/2048xorig/filters:format_auto-!!-:strip_icc-!!-/2017/04/19/743/n/41542884/5429b59c8e78fbc4_MCDTITA_FE014_H_1_.JPG'
    )

    with overview:
        st.title('Czy przeżyłbyś katastrofę "Titanica"?')

    with left:
        age = st.slider('Wiek', value=30, min_value=1, max_value=100)
        pclass = st.selectbox('Klasa biletu', list(pclass_d.keys()), format_func=lambda x: pclass_d[x])
        sibsp = st.number_input('Liczba rodzeństwa / małżonków na pokładzie', min_value=0, max_value=10, value=0)

    with right:
        sex = st.radio('Płeć', list(sex_d.keys()), format_func=lambda x: sex_d[x])
        fare = st.slider('Cena biletu', min_value=0.0, max_value=500.0, value=50.0)
        parch = st.number_input('Liczba rodziców / dzieci na pokładzie', min_value=0, max_value=10, value=0)
        embarked = st.selectbox('Port wejścia na pokład', list(embarked_d.keys()), format_func=lambda x: embarked_d[x])

    with prediction:
        st.header('Predykcja')

        if st.button('Sprawdź'):
            sex_male = 1 if sex == 1 else 0
            embarked_q = 1 if embarked == 'Q' else 0
            embarked_s = 1 if embarked == 'S' else 0

            features = pd.DataFrame([{
                'Pclass': pclass,
                'Age': age,
                'SibSp': sibsp,
                'Parch': parch,
                'Fare': fare,
                'Sex_male': sex_male,
                'Embarked_Q': embarked_q,
                'Embarked_S': embarked_s,
            }])

            pred = model.predict(features)[0]

            if pred == 1:
                st.success('Model przewiduje, że przeżyjesz 🚢')
            else:
                st.error('Model przewiduje, że nie przeżyjesz 💀')


if __name__ == '__main__':
    main()