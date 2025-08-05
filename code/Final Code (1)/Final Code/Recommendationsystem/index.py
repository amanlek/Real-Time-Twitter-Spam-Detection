from django.shortcuts import render
import pymysql
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from django.conf import settings
import os
import numpy as np

# ✅ Use non-GUI backend to avoid Tkinter-related crashes
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

# Database Connectivity
mydb = pymysql.connect(host="localhost", user="root", password="root", database="twitter_spam_detection")

# Load dataset
df = pd.read_csv('C:/Users/amanl/Downloads/tweet/tweet/code/Final Code (1)/Final Code/Recommendationsystem/dataset/archive (8)/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df.dropna(inplace=True) 

# ML models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(),
    'Naive Bayes': MultinomialNB(),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# Graph Generator
def generate_and_save_graph(ratio, accuracies, save_path):
    model_names = list(accuracies.keys())
    scores = [acc[1] for acc in accuracies.values()]

    plt.figure(figsize=(10, 6))
    plt.bar(model_names, scores, color='skyblue')
    plt.ylabel('Accuracy')
    plt.title(f'Model Accuracies for {ratio} Split')
    plt.ylim(0, 1)
    for i, v in enumerate(scores):
        plt.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Main tweet prediction and result view
def send_tweet(request):
    if request.method == 'POST':
        tweet = request.POST.get('tweet')
        split_ratio = request.POST.get('split_ratio')
        all_ratios = request.POST.get('all_ratios')

        ratios = {
            '50-50': (0.5, 0.5),
            '25-75': (0.25, 0.75),
            '45-55': (0.45, 0.55),
            '30-70': (0.3, 0.7),
        }

        results = []
        graphs = []
        majority_result = None

        if all_ratios:
            for ratio in ratios.keys():
                train_size, test_size = ratios[ratio]

                X_train_texts, X_test_texts, y_train, y_test = train_test_split(
                    df['message'], df['label'], test_size=test_size, train_size=train_size, random_state=42
                )

                vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
                X_train = vectorizer.fit_transform(X_train_texts)
                X_test = vectorizer.transform(X_test_texts)

                accuracies = {}
                predictions_list = []

                for name, model in models.items():
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)
                    accuracies[name] = (model, accuracy)

                # Save graph
                graph_filename = f"{ratio}.png"
                graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
                generate_and_save_graph(ratio, accuracies, graph_path)
                graphs.append(f"{settings.MEDIA_URL}{graph_filename}")

                # Predict the tweet
                for algorithm, (model, accuracy) in accuracies.items():
                    tweet_vectorized = vectorizer.transform([tweet])
                    prediction = model.predict(tweet_vectorized)
                    tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
                    results.append({
                        'algorithm': algorithm,
                        'accuracy': accuracy,
                        'tweet': tweet_type,
                        'ratio': ratio
                    })
                    predictions_list.append(prediction[0])

                # Majority voting per ratio
                majority_label = np.bincount(predictions_list).argmax()
                majority_result = 'Spam' if majority_label == 1 else 'Not Spam'

            return render(request, 'tweet_results.html', {
                'results': results,
                'tweet': tweet,
                'graphs': graphs,
                'majority_result': majority_result
            })

        if split_ratio in ratios:
            train_size, test_size = ratios[split_ratio]

            X_train_texts, X_test_texts, y_train, y_test = train_test_split(
                df['message'], df['label'], test_size=test_size, train_size=train_size, random_state=42
            )

            vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
            X_train = vectorizer.fit_transform(X_train_texts)
            X_test = vectorizer.transform(X_test_texts)

            accuracies = {}
            predictions_list = []

            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                accuracies[name] = (model, accuracy)

            graph_filename = f"{split_ratio}.png"
            graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
            generate_and_save_graph(split_ratio, accuracies, graph_path)

            for algorithm, (model, accuracy) in accuracies.items():
                tweet_vectorized = vectorizer.transform([tweet])
                prediction = model.predict(tweet_vectorized)
                tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
                results.append({
                    'algorithm': algorithm,
                    'accuracy': accuracy,
                    'tweet': tweet_type,
                })
                predictions_list.append(prediction[0])

            spam_votes = sum(predictions_list)  # Count how many models predicted 'Spam' (i.e., 1s)

# Majority rule: if 2 or more predict Spam, it's Spam
            majority_result = 'Spam' if spam_votes >= 2 else 'Not Spam'

            return render(request, 'tweet_results.html', {
                'results': results,
                'tweet': tweet,
                'graphs': [f"{settings.MEDIA_URL}{graph_filename}"],
                'majority_result': majority_result
            })   


            # majority_label = np.bincount(predictions_list).argmax()
            # majority_result = 'Spam' if majority_label == 1 else 'Not Spam'
            

            # return render(request, 'tweet_results.html', {
            #     'results': results,
            #     'tweet': tweet,
            #     'graphs': [f"{settings.MEDIA_URL}{graph_filename}"],
            #     'majority_result': majority_result
            # })

    return render(request, 'send_tweet.html')



# from django.shortcuts import render
# import pymysql
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.linear_model import LogisticRegression
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score
# from sklearn.feature_extraction.text import TfidfVectorizer
# from django.conf import settings
# import os

# # ✅ Use non-GUI backend to avoid Tkinter-related crashes
# import matplotlib
# matplotlib.use('Agg')  
# import matplotlib.pyplot as plt

# # Database Connectivity
# mydb = pymysql.connect(host="localhost", user="root", password="root", database="twitter_spam_detection")

# # Load dataset
# df = pd.read_csv('C:/Users/amanl/Downloads/tweet/tweet/code/Final Code (1)/Final Code/Recommendationsystem/dataset/archive (8)/spam.csv', encoding='latin-1')
# df = df[['v1', 'v2']]
# df.columns = ['label', 'message']
# df['label'] = df['label'].map({'ham': 0, 'spam': 1})
# df.dropna(inplace=True) 

# # df = df[['v1', 'v2']]
# # df.columns = ['label', 'message']
# # df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# # ML models
# models = {
#     'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
#     'Logistic Regression': LogisticRegression(),
#     'Naive Bayes': MultinomialNB(),
#     'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
# }

# # Graph Generator
# def generate_and_save_graph(ratio, accuracies, save_path):
#     model_names = list(accuracies.keys())
#     scores = [acc[1] for acc in accuracies.values()]

#     plt.figure(figsize=(10, 6))
#     plt.bar(model_names, scores, color='skyblue')
#     plt.ylabel('Accuracy')
#     plt.title(f'Model Accuracies for {ratio} Split')
#     plt.ylim(0, 1)
#     for i, v in enumerate(scores):
#         plt.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom')

#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()

# # Main tweet prediction and result view
# def send_tweet(request):
#     if request.method == 'POST':
#         tweet = request.POST.get('tweet')
#         split_ratio = request.POST.get('split_ratio')
#         all_ratios = request.POST.get('all_ratios')

#         ratios = {
#             '50-50': (0.5, 0.5),
#             '25-75': (0.25, 0.75),
#             '45-55': (0.45, 0.55),
#             '30-70': (0.3, 0.7),
#         }

#         results = []
#         graphs = []

#         if all_ratios:
#             for ratio in ratios.keys():
#                 train_size, test_size = ratios[ratio]

#                 X_train_texts, X_test_texts, y_train, y_test = train_test_split(
#                     df['message'], df['label'], test_size=test_size, train_size=train_size, random_state=42
#                 )

#                 vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
#                 X_train = vectorizer.fit_transform(X_train_texts)
#                 X_test = vectorizer.transform(X_test_texts)

#                 accuracies = {}
#                 for name, model in models.items():
#                     model.fit(X_train, y_train)
#                     y_pred = model.predict(X_test)
#                     accuracy = accuracy_score(y_test, y_pred)
#                     accuracies[name] = (model, accuracy)

#                 # Save graph
#                 graph_filename = f"{ratio}.png"
#                 graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
#                 generate_and_save_graph(ratio, accuracies, graph_path)
#                 graphs.append(f"{settings.MEDIA_URL}{graph_filename}")

#                 # Predict the tweet
#                 for algorithm, (model, accuracy) in accuracies.items():
#                     tweet_vectorized = vectorizer.transform([tweet])
#                     prediction = model.predict(tweet_vectorized)
#                     tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
#                     results.append({
#                         'algorithm': algorithm,
#                         'accuracy': accuracy,
#                         'tweet': tweet_type,
#                         'ratio': ratio
#                     })

#             return render(request, 'tweet_results.html', {
#                 'results': results,
#                 'tweet': tweet,
#                 'graphs': graphs
#             })

#         # Single ratio selected
#         if split_ratio in ratios:
#             train_size, test_size = ratios[split_ratio]

#             X_train_texts, X_test_texts, y_train, y_test = train_test_split(
#                 df['message'], df['label'], test_size=test_size, train_size=train_size, random_state=42
#             )

#             vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
#             X_train = vectorizer.fit_transform(X_train_texts)
#             X_test = vectorizer.transform(X_test_texts)

#             accuracies = {}
#             for name, model in models.items():
#                 model.fit(X_train, y_train)
#                 y_pred = model.predict(X_test)
#                 accuracy = accuracy_score(y_test, y_pred)
#                 accuracies[name] = (model, accuracy)

#             graph_filename = f"{split_ratio}.png"
#             graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
#             generate_and_save_graph(split_ratio, accuracies, graph_path)

#             for algorithm, (model, accuracy) in accuracies.items():
#                 tweet_vectorized = vectorizer.transform([tweet])
#                 prediction = model.predict(tweet_vectorized)
#                 tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
#                 results.append({
#                     'algorithm': algorithm,
#                     'accuracy': accuracy,
#                     'tweet': tweet_type,
#                 })

#             return render(request, 'tweet_results.html', {
#                 'results': results,
#                 'tweet': tweet,
#                 'graphs': [f"{settings.MEDIA_URL}{graph_filename}"]
#             })

#     return render(request, 'send_tweet.html')



# from django.shortcuts import render
# import pymysql
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.linear_model import LogisticRegression
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score
# from sklearn.feature_extraction.text import TfidfVectorizer
# import matplotlib.pyplot as plt
# from django.conf import settings
# import os

# # Database Connectivity
# mydb = pymysql.connect(host="localhost", user="root", password="root", database="twitter_spam_detection")

# # Load dataset and prepare models
# def load_models():
#     df = pd.read_csv('C:/Users/amanl/Downloads/tweet/tweet/code/Final Code (1)/Final Code/Recommendationsystem/dataset/archive (8)/spam.csv', encoding='latin-1')
#     df = df[['v1', 'v2']]
#     df.columns = ['label', 'message']
#     df['label'] = df['label'].map({'ham': 0, 'spam': 1})

#     # Feature Extraction
#     vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
#     X = vectorizer.fit_transform(df['message'])
#     y = df['label']

#     return vectorizer, X, y

# # Load models at startup
# vectorizer, X, y = load_models()

# # Initialize models
# models = {
#     'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
#     'Logistic Regression': LogisticRegression(),
#     'Naive Bayes': MultinomialNB(),
#     'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
# }

# def generate_and_save_graph(ratio, accuracies, save_path):
#     models = list(accuracies.keys())
#     scores = [acc[1] for acc in accuracies.values()]

#     # Create a bar graph
#     plt.figure(figsize=(10, 6))
#     plt.bar(models, scores, color='skyblue')
#     plt.ylabel('Accuracy (%)')
#     plt.title(f'Model Accuracies for {ratio} Split')
#     plt.ylim(0, 1)
#     for i, v in enumerate(scores):
#         plt.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom')

#     # Save the graph
#     plt.savefig(save_path)
#     plt.close()


# def send_tweet(request):
#     if request.method == 'POST':
#         tweet = request.POST.get('tweet')
#         split_ratio = request.POST.get('split_ratio')
#         all_ratios = request.POST.get('all_ratios')  # Check if the button for all ratios was clicked

#         # Define training/testing splits
#         ratios = {
#             '50-50': (0.5, 0.5),
#             '25-75': (0.25, 0.75),
#             '45-55': (0.45, 0.55),
#             '30-70': (0.3, 0.7),
#         }

#         results = []
#         graphs = []  # To store graph paths

#         if all_ratios:  # If the "Check All Ratios" button was clicked
#             for ratio in ratios.keys():
#                 train_size, test_size = ratios[ratio]
#                 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, train_size=train_size, random_state=42)

#                 # Initialize models and calculate accuracies
#                 accuracies = {}
#                 for name, model in models.items():
#                     model.fit(X_train, y_train)
#                     y_pred = model.predict(X_test)
#                     accuracy = accuracy_score(y_test, y_pred)
#                     accuracies[name] = (model, accuracy)

#                 # Generate and save graph
#                 graph_filename = f"{ratio}.png"
#                 graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
#                 generate_and_save_graph(ratio, accuracies, graph_path)
#                 graphs.append(f"{settings.MEDIA_URL}{graph_filename}")  # Store graph paths

#                 # Prepare results for each ratio
#                 for algorithm, (model, accuracy) in accuracies.items():
#                     tweet_vectorized = vectorizer.transform([tweet])
#                     prediction = model.predict(tweet_vectorized)
#                     tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
#                     results.append({
#                         'algorithm': algorithm,
#                         'accuracy': accuracy,
#                         'tweet': tweet_type,
#                         'ratio': ratio
#                     })

#             return render(request, 'tweet_results.html', {
#                 'results': results,
#                 'tweet': tweet,
#                 'graphs': graphs
#             })

#         # If a specific ratio is selected
#         if split_ratio in ratios:
#             train_size, test_size = ratios[split_ratio]
#             X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, train_size=train_size, random_state=42)

#             # Initialize models and calculate accuracies
#             accuracies = {}
#             for name, model in models.items():
#                 model.fit(X_train, y_train)
#                 y_pred = model.predict(X_test)
#                 accuracy = accuracy_score(y_test, y_pred)
#                 accuracies[name] = (model, accuracy)

#             # Generate and save graph
#             graph_filename = f"{split_ratio}.png"
#             graph_path = os.path.join(settings.MEDIA_ROOT, graph_filename)
#             generate_and_save_graph(split_ratio, accuracies, graph_path)

#             # Prepare results for rendering
#             for algorithm, (model, accuracy) in accuracies.items():
#                 tweet_vectorized = vectorizer.transform([tweet])
#                 prediction = model.predict(tweet_vectorized)
#                 tweet_type = 'spam' if prediction[0] == 1 else 'non-spam'
#                 results.append({
#                     'algorithm': algorithm,
#                     'accuracy': accuracy,
#                     'tweet': tweet_type,
#                 })

#             return render(request, 'tweet_results.html', {
#                 'results': results,
#                 'tweet': tweet,
#                 'graphs': [f"{settings.MEDIA_URL}{graph_filename}"]
#             })

#     return render(request, 'send_tweet.html')

def tweet_results(request):
    return render(request, "tweet_results.html")

# Additional views (signup, signin, etc.) remain unchanged



#######################################################################################################################





def Dashboard(request):
    return render(request,"Dashboard.html")

def index(request):
    return render(request,"index.html")

def about(request):
    return render(request,"about.html")

def contact(request):
    return render(request,"contact.html")

def member(request):
    return render(request,"member.html")

def registration(request):
    return render(request,"registration.html")

def Reg(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        email = request.POST.get('email')
        contact = request.POST.get('contact')
        password = request.POST.get('password')
        
        # Insert the data into the database 
        sql = "INSERT INTO registration(name, email, contact, password) VALUES (%s, %s, %s, %s)"
        values = (name, email, contact, password)
        cur = mydb.cursor()
        cur.execute(sql, values)
        mydb.commit()
        
        # Fetch user ID
        cur.execute("SELECT uid FROM registration WHERE email = %s", (email,))
        uid = cur.fetchone()
        
        if uid:
            request.session['uid'] = uid[0]
        
        return render(request, "login.html")

def login(request):
    return render(request, "login.html")

def dologin(request):
    user_email = request.POST.get('email')
    passw = request.POST.get('password')
    
    # Validate user credentials
    sql = "SELECT * FROM registration"
    c1 = mydb.cursor()
    c1.execute(sql)
    rows = c1.fetchall()
   
    ispresent = False
    user_id = ""
    for x in rows:
        if user_email == x[2] and passw == x[4]:
            user_id = x[0]
            ispresent = True
            
    if ispresent:
        request.session['id'] = user_id
        return render(request, "Dashboard.html")
    else:
        return render(request, "login.html")


def Logout(request):
    return render(request, "index.html")

