import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# === Page Config ===
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# === Load Data ===
@st.cache_data
def load_data():
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
    movies = movies.merge(credits, on='title')
    return movies

# === Prepare Data ===
@st.cache_data
def prepare_data(movies):
    movies = movies[['title', 'overview', 'genres', 'keywords', 'vote_average', 'release_date']].copy()
    movies = movies.dropna()
    movies['tags'] = movies['overview'] + ' ' + movies['genres'] + ' ' + movies['keywords']
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()
    similarity = cosine_similarity(vectors)
    return movies.reset_index(drop=True), similarity

# === Recommendation Function ===
def recommend(movie_title, movies, similarity):
    if movie_title not in movies['title'].values:
        return []
    idx = movies[movies['title'] == movie_title].index[0]
    distances = sorted(
        list(enumerate(similarity[idx])),
        reverse=True, key=lambda x: x[1]
    )[1:11]
    recommended = []
    for i in distances:
        movie = movies.iloc[i[0]]
        recommended.append({
            'title': movie['title'],
            'rating': round(movie['vote_average'], 1),
            'release': str(movie['release_date'])[:4]
        })
    return recommended

# === UI ===
st.title("🎬 Movie Recommendation App")
st.markdown("##### Select a movie you like — and we'll suggest similar ones!")
st.markdown("---")

# Load data
with st.spinner('Loading movies...'):
    movies = load_data()
    movies_clean, similarity = prepare_data(movies)

# Movie selection
col1, col2 = st.columns([3, 1])
with col1:
    selected_movie = st.selectbox(
        "🔍 Select your movies:",
        sorted(movies_clean['title'].values)
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    recommend_btn = st.button("🎯 Recommend!", use_container_width=True)

# Show recommendations
if recommend_btn:
    recommendations = recommend(selected_movie, movies_clean, similarity)

    if recommendations:
        st.markdown(f"### 🎬 Top 10 Movies Similar to '{selected_movie}':")
        st.markdown("---")

        col1, col2 = st.columns(2)
        for i, movie in enumerate(recommendations):
            if i % 2 == 0:
                with col1:
                    st.markdown(f"""
                    <div style='background-color: #1e1e2e; padding: 15px;
                    border-radius: 10px; margin: 5px 0;
                    border-left: 4px solid #e50914;'>
                        <h4 style='color: #ffffff; margin: 0;'>
                            {i+1}. {movie['title']}
                        </h4>
                        <p style='color: #aaaaaa; margin: 5px 0 0 0;'>
                            ⭐ {movie['rating']} | 📅 {movie['release']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                with col2:
                    st.markdown(f"""
                    <div style='background-color: #1e1e2e; padding: 15px;
                    border-radius: 10px; margin: 5px 0;
                    border-left: 4px solid #e50914;'>
                        <h4 style='color: #ffffff; margin: 0;'>
                            {i+1}. {movie['title']}
                        </h4>
                        <p style='color: #aaaaaa; margin: 5px 0 0 0;'>
                            ⭐ {movie['rating']} | 📅 {movie['release']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        st.error("Movie not found!")
# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>Built by Jesan Khan | "
    "Data: TMDB 5000 Movies Dataset</p>",
    unsafe_allow_html=True
)