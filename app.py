import streamlit as st 
import pickle 

with open(r"C:\Users\DELL\OneDrive\Desktop\internship_\sentiment_project3\sentiment_model (2).pkl","rb") as f:
    model=pickle.load(f)
    
with open(r"C:\Users\DELL\OneDrive\Desktop\internship_\sentiment_project3\vectorizer (2).pkl","rb") as f:
    vectorizer=pickle.load(f)
    
    
label_mapping={
    -1:"Negative",
    0:"Neutral",
    1:"Positive"
}


def predict_sentiment(text):
    review_tfidf=vectorizer.transform([text])
    proba=model.predict_proba(review_tfidf)[0]
    proba_dict={label_mapping[cls]:prob for cls,prob in zip(model.classes_,proba)}
    
    if proba_dict["Positive"] < 0.45 and proba_dict["Negative"] > proba_dict["Neutral"]:
        final_label = "Negative"
    elif proba_dict["Negative"] > 0.35 and (proba_dict["Positive"] - proba_dict["Negative"]) < 0.05:
        final_label = "Negative"
    elif proba_dict["Neutral"] > 0.40 and max(proba_dict.values()) - proba_dict["Neutral"] < 0.1:
        final_label = "Neutral"
    else:
        final_label = max(proba_dict, key=proba_dict.get)
        
    return final_label,proba_dict
        
    
st.title("Sentiment Analysis App")
text=st.text_area("Enter your review:")

if st.button("Predict"):
    if text.strip()!="":
        sentiment,probs=predict_sentiment(text)
        
        if sentiment=="Positive":
            st.markdown(f"### Predicted Sentiment: <span style='color:green'>{sentiment}</span>",unsafe_allow_html=True)
        elif sentiment=="Negative":
            st.markdown(f"### Predicted Sentiment: <span style='color:red'>{sentiment}</span>",unsafe_allow_html=True)
        else:
            st.markdown(f"### Predicted Sentiment: <span style='color:black'>{sentiment}</span>",unsafe_allow_html=True)
        st.write('### Probabilities:')
        st.json(probs)
    else:
        st.warning("Please enter a review before analyzing")

    