import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:

    def __init__(self, dataset):

        print("Loading movie dataset...")

        self.movies = pd.read_csv(dataset)

        # Replace missing genres with an empty string
        self.movies["genres"] = self.movies["genres"].fillna("")

        # Convert genres into vectors
        vectorizer = CountVectorizer(token_pattern=r'[^|]+')

        genre_matrix = vectorizer.fit_transform(self.movies["genres"])

        # Calculate similarity
        self.similarity = cosine_similarity(genre_matrix)

        print("Dataset loaded successfully!\n")

    def recommend_movies(self, movie_title):

        # Check whether the movie exists
        if movie_title not in self.movies["title"].values:
            return None

        movie_index = self.movies[
            self.movies["title"] == movie_title
        ].index[0]

        similarity_scores = list(
            enumerate(self.similarity[movie_index])
        )

        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        recommendations = []

        for movie in similarity_scores[1:6]:

            title = self.movies.iloc[movie[0]]["title"]

            recommendations.append(title)

        return recommendations


def main():

    recommender = MovieRecommender("data/movies.csv")

    print("=" * 55)
    print(" AI Movie Recommendation System ")
    print("=" * 55)

    while True:

        print("\nType the name of a movie.")
        print("Type 'quit' to exit.\n")

        movie = input("Movie: ")

        if movie.lower() == "quit":
            print("\nGoodbye!")
            break

        recommendations = recommender.recommend_movies(movie)

        if recommendations is None:

            print("\nMovie not found.")
            print("Please check the spelling.")

        else:

            print("\nRecommended Movies:\n")

            for i, title in enumerate(recommendations, start=1):
                print(f"{i}. {title}")


if __name__ == "__main__":
    main()