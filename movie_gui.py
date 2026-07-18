import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:

    def __init__(self, dataset):

        self.movies = pd.read_csv(dataset)

        self.movies["genres"] = self.movies["genres"].fillna("")

        vectorizer = CountVectorizer(token_pattern=r'[^|]+')

        genre_matrix = vectorizer.fit_transform(
            self.movies["genres"]
        )

        self.similarity = cosine_similarity(genre_matrix)

    # ----------------------------------------------------
    # Search movie using partial or exact title
    # ----------------------------------------------------
    def search_movie(self, keyword):

        keyword = keyword.strip().lower()

        for title in self.movies["title"]:

            if keyword in title.lower():

                return title

        return None

    # ----------------------------------------------------
    # Recommend similar movies
    # ----------------------------------------------------
    def recommend(self, keyword):

        movie_title = self.search_movie(keyword)

        if movie_title is None:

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

            row = self.movies.iloc[movie[0]]

            recommendations.append(
                (
                    row["title"],
                    row["genres"]
                )
            )

        return movie_title, recommendations


# --------------------------------------------------------
# Load recommender
# --------------------------------------------------------

recommender = MovieRecommender("data/movies.csv")


# --------------------------------------------------------
# Recommend button
# --------------------------------------------------------

def recommend_movies():

    keyword = movie_entry.get()

    results_box.delete(0, tk.END)

    if keyword.strip() == "":

        messagebox.showwarning(
            "Input Required",
            "Please enter a movie title."
        )

        return

    result = recommender.recommend(keyword)

    if result is None:

        messagebox.showerror(
            "Movie Not Found",
            "No movie matched your search."
        )

        status_label.config(
            text="Movie not found."
        )

        return

    movie_title, recommendations = result

    status_label.config(
        text=f"Recommendations for: {movie_title}"
    )

    results_box.insert(
        tk.END,
        f"Selected Movie: {movie_title}"
    )

    results_box.insert(
        tk.END,
        ""
    )

    results_box.insert(
        tk.END,
        "Top 5 Recommendations"
    )

    results_box.insert(
        tk.END,
        "-------------------------------------------"
    )

    for number, movie in enumerate(
            recommendations,
            start=1):

        title, genres = movie

        results_box.insert(
            tk.END,
            f"{number}. {title}"
        )

        results_box.insert(
            tk.END,
            f"   Genres: {genres}"
        )

        results_box.insert(
            tk.END,
            ""
        )


# --------------------------------------------------------
# Clear button
# --------------------------------------------------------

def clear_results():

    movie_entry.delete(0, tk.END)

    results_box.delete(0, tk.END)

    status_label.config(text="Ready")


# --------------------------------------------------------
# Exit button
# --------------------------------------------------------

def exit_program():

    root.destroy()


# --------------------------------------------------------
# GUI
# --------------------------------------------------------

root = tk.Tk()

root.title("AI Movie Recommendation System")

root.geometry("760x650")

root.configure(bg="#EAF2F8")


title = tk.Label(

    root,

    text="🎬 AI Movie Recommendation System",

    font=("Arial", 22, "bold"),

    bg="#EAF2F8",

    fg="#154360"

)

title.pack(pady=15)


instruction = tk.Label(

    root,

    text="Enter a movie title (partial or full)",

    font=("Arial", 12),

    bg="#EAF2F8"

)

instruction.pack()


movie_entry = tk.Entry(

    root,

    width=50,

    font=("Arial", 14)

)

movie_entry.pack(pady=10)


button_frame = tk.Frame(

    root,

    bg="#EAF2F8"

)

button_frame.pack(pady=10)


recommend_button = tk.Button(

    button_frame,

    text="Recommend",

    width=15,

    bg="#2471A3",

    fg="white",

    font=("Arial", 11, "bold"),

    command=recommend_movies

)

recommend_button.grid(row=0, column=0, padx=10)


clear_button = tk.Button(

    button_frame,

    text="Clear",

    width=15,

    bg="#F39C12",

    fg="white",

    font=("Arial", 11, "bold"),

    command=clear_results

)

clear_button.grid(row=0, column=1, padx=10)


exit_button = tk.Button(

    button_frame,

    text="Exit",

    width=15,

    bg="#C0392B",

    fg="white",

    font=("Arial", 11, "bold"),

    command=exit_program

)

exit_button.grid(row=0, column=2, padx=10)


scrollbar = tk.Scrollbar(root)

scrollbar.pack(side=tk.RIGHT, fill=tk.Y)


results_box = tk.Listbox(

    root,

    width=95,

    height=22,

    font=("Consolas", 10),

    yscrollcommand=scrollbar.set

)

results_box.pack(padx=20, pady=20)


scrollbar.config(command=results_box.yview)


status_label = tk.Label(

    root,

    text="Ready",

    relief=tk.SUNKEN,

    anchor="w",

    bg="#D6EAF8",

    font=("Arial", 10)

)

status_label.pack(fill=tk.X, side=tk.BOTTOM)


root.mainloop()