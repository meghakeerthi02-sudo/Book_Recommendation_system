
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics.pairwise import cosine_similarity

# Load saved recommendation model
model = joblib.load("recommendation_model.pkl")

# Load model variables
user_seen_books = model["user_seen_books"]
popular_isbns = model["popular_isbns"]

user_map_train = model["user_map_train"]
train_user_book_matrix = model["train_user_book_matrix"]
train_book_similarity = model["train_book_similarity"]
book_ids_train = model["book_ids_train"]

content_train_indices = model["content_train_indices"]
tfidf_train_matrix = model["tfidf_train_matrix"]
content_train_books = model["content_train_books"]

books = model["books"]

st.set_page_config(
    page_title="Hybrid Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Hybrid Book Recommendation System")
st.write("Get personalized book recommendations using a hybrid model.")

# 1. Popularity-based recommendations
def recommend_popular_for_user(user_id, n=10):

    seen = user_seen_books.get(user_id, set())

    recommendations = [
        isbn for isbn in popular_isbns
        if isbn not in seen
    ]

    return recommendations[:n]


# 2. Collaborative filtering recommendations
def recommend_collaborative(user_id, n=10):

    if user_id not in user_map_train:
        return []

    user_index = user_map_train[user_id]

    user_ratings = train_user_book_matrix[user_index]

    scores = user_ratings.dot(
        train_book_similarity
    ).toarray().flatten()

    seen_indices = user_ratings.indices
    scores[seen_indices] = -1

    top_indices = np.argsort(scores)[::-1]

    recommendations = []

    for index in top_indices:

        if scores[index] <= 0:
            break

        recommendations.append(book_ids_train[index])

        if len(recommendations) == n:
            break

    return recommendations


# 3. Content-based recommendations
def recommend_content_for_user(user_id, n=10):

    seen_books = user_seen_books.get(user_id, set())

    available_indices = [
        content_train_indices[isbn]
        for isbn in seen_books
        if isbn in content_train_indices.index
    ]

    if not available_indices:
        return []

    user_profile = np.asarray(
        tfidf_train_matrix[available_indices].mean(axis=0)
    ).reshape(1, -1)

    similarity_scores = cosine_similarity(
        user_profile,
        tfidf_train_matrix
    ).ravel()

    similarity_scores[available_indices] = -1

    top_indices = np.argsort(similarity_scores)[::-1]

    recommendations = []

    for index in top_indices:

        if similarity_scores[index] <= 0:
            break

        recommendations.append(
            content_train_books.iloc[index]["ISBN"]
        )

        if len(recommendations) == n:
            break

    return recommendations

# 4. Hybrid recommendation function
def hybrid_recommendation(user_id, n=10):

    popular = recommend_popular_for_user(user_id, 20)

    collaborative = recommend_collaborative(user_id, 20)

    content = recommend_content_for_user(user_id, 20)

    scores = {}

    for rank, isbn in enumerate(popular):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    for rank, isbn in enumerate(collaborative):
        scores[isbn] = scores.get(isbn, 0) + 0.4 / (rank + 1)

    for rank, isbn in enumerate(content):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    ranked_books = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = pd.DataFrame(
        ranked_books[:n],
        columns=["ISBN", "Hybrid_Score"]
    )

    recommendations = recommendations.merge(
        books[["ISBN", "Book-Title", "Book-Author"]].drop_duplicates("ISBN"),
        on="ISBN",
        how="left"
    )

    recommendations = recommendations.dropna(
        subset=["Book-Title", "Book-Author"]
    )

    recommendations = recommendations.drop_duplicates(
        subset=["Book-Title"]
    )

    return recommendations.head(n).reset_index(drop=True)

# User Interface

st.sidebar.header("Find Your Books")

user_id = st.sidebar.number_input(
    "Enter your User ID",
    min_value=1,
    step=1
)

if st.sidebar.button("Get Recommendations"):

    recommendations = hybrid_recommendation(
        int(user_id),
        n=10
    )

    if recommendations.empty:

        st.warning(
            "No recommendations available for this User ID."
        )

    else:

        st.subheader("📚 Your Recommended Books")

        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )

        st.success(
            f"Found {len(recommendations)} book recommendations!"
        )

# Updated Hybrid Recommendation Function
def hybrid_recommendation(user_id, n=10):

    popular = recommend_popular_for_user(user_id, 20)
    collaborative = recommend_collaborative(user_id, 20)
    content = recommend_content_for_user(user_id, 20)

    scores = {}

    for rank, isbn in enumerate(popular):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    for rank, isbn in enumerate(collaborative):
        scores[isbn] = scores.get(isbn, 0) + 0.4 / (rank + 1)

    for rank, isbn in enumerate(content):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    ranked_books = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = pd.DataFrame(
        ranked_books,
        columns=["ISBN", "Hybrid_Score"]
    )

    recommendations = recommendations.merge(
        books[["ISBN", "Book-Title", "Book-Author"]].drop_duplicates("ISBN"),
        on="ISBN",
        how="left"
    )

    recommendations = recommendations.dropna(
        subset=["Book-Title", "Book-Author"]
    )

    recommendations = recommendations[
        recommendations["Book-Author"].str.strip() != ""
    ]

    recommendations = recommendations.drop_duplicates(
        subset=["Book-Title"]
    )

    return recommendations.head(n).reset_index(drop=True)

# Improved Hybrid Recommendation Function
def hybrid_recommendation(user_id, n=10):

    candidate_count = 100

    popular = recommend_popular_for_user(user_id, candidate_count)
    collaborative = recommend_collaborative(user_id, candidate_count)
    content = recommend_content_for_user(user_id, candidate_count)

    scores = {}

    for rank, isbn in enumerate(popular):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    for rank, isbn in enumerate(collaborative):
        scores[isbn] = scores.get(isbn, 0) + 0.4 / (rank + 1)

    for rank, isbn in enumerate(content):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    ranked_books = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = pd.DataFrame(
        ranked_books,
        columns=["ISBN", "Hybrid_Score"]
    )

    recommendations = recommendations.merge(
        books[["ISBN", "Book-Title", "Book-Author"]].drop_duplicates("ISBN"),
        on="ISBN",
        how="left"
    )

    recommendations = recommendations.dropna(
        subset=["Book-Title", "Book-Author"]
    )

    recommendations = recommendations[
        recommendations["Book-Title"].str.strip().ne("") &
        recommendations["Book-Author"].str.strip().ne("")
    ]

    recommendations = recommendations.drop_duplicates(
        subset=["Book-Title"]
    )

    return recommendations.head(n).reset_index(drop=True)

# Improved Hybrid Recommendation Function
def hybrid_recommendation(user_id, n=10):

    candidate_count = 100

    popular = recommend_popular_for_user(user_id, candidate_count)
    collaborative = recommend_collaborative(user_id, candidate_count)
    content = recommend_content_for_user(user_id, candidate_count)

    scores = {}

    for rank, isbn in enumerate(popular):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    for rank, isbn in enumerate(collaborative):
        scores[isbn] = scores.get(isbn, 0) + 0.4 / (rank + 1)

    for rank, isbn in enumerate(content):
        scores[isbn] = scores.get(isbn, 0) + 0.3 / (rank + 1)

    ranked_books = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = pd.DataFrame(
        ranked_books,
        columns=["ISBN", "Hybrid_Score"]
    )

    recommendations = recommendations.merge(
        books[["ISBN", "Book-Title", "Book-Author"]].drop_duplicates("ISBN"),
        on="ISBN",
        how="left"
    )

    recommendations = recommendations.dropna(
        subset=["Book-Title", "Book-Author"]
    )

    recommendations = recommendations[
        recommendations["Book-Title"].str.strip().ne("") &
        recommendations["Book-Author"].str.strip().ne("")
    ]

    recommendations = recommendations.drop_duplicates(
        subset=["Book-Title"]
    )

    return recommendations.head(n).reset_index(drop=True)
