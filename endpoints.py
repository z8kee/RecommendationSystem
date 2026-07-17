import fastapi, database, random, xgboost, numpy as np, asyncio
import pickle
import os
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from build_features import FeatureEngine, RecommendationEngine, RankerModel

app = fastapi.FastAPI()
data = database.Database()
feat = FeatureEngine(data)
rec = RecommendationEngine()

# Load trained model if it exists
ranker_model = None
feature_names = None
if os.path.exists('important/model.pkl'):
    try:
        with open('important/model.pkl', 'rb') as f:
            model_data = pickle.load(f)
            ranker_model = model_data['model']
            feature_names = model_data['feature_names']
        print("✓ Loaded trained XGBoost model")
    except Exception as e:
        print(f"Warning: Could not load model.pkl: {e}")

attributes = {'articleid': 0, 'category': 1, 'subcategory': 2, 'title': 3, 'abstract': 4, 'url': 5}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)
# create a login endpoint
@app.post("/login")
async def login(username: str, password: str):
    user = data.get_user(username)
    if not user:
        return {"error": "User not found"}

    # Check if the password is correct
    if not data.check_password(user, password):
        return {"error": "Incorrect password"}

    return {"message": "Login successful"}

@app.post("/register")
async def register(username: str = None, age: int = None, gender: str = None, password: str = None):
    # Check for missing parameters
    if not username or not age or not gender or not password:
        return {"error": "Missing required fields: username, age, gender, password"}
    
    user = data.get_user(username)
    if user:
        return {"error": "User already exists"}

    if len(username) < 3 or len(username) > 20:
        return {"error": "Username must be between 3 and 20 characters"}

    if age < 0 or age > 150:
        return {"error": "Age must be a valid number between 0 and 150"}

    if gender.lower() not in ["male", "female", "other"]:
        return {"error": "Invalid gender. Choose: male, female, or other"}

    if len(password) < 6:
        return {"error": "Password must be at least 6 characters long"}
    
    if not any(char in password for char in ["!", "@", "#", "$", "%", "^", "&", "*", "(", ")", "-", "_", "+", "=", "[", "]"]):
        return {"error": "Password must contain at least one special character: ! @ # $ % ^ & * ( ) - _ + = [ ]"}
    
    try:
        data.insert_user(username, age, gender.lower(), password)
        return {"message": "User registered successfully"}
    except Exception as e:
        return {"error": f"Registration failed: {str(e)}"}


# # create a feed endpoint that accepts a user id, returns personalized ranked articles using FAISS + XGBoost
@app.get("/feed")
async def feed(userid: str):
    try:
        # Get user's history once to use for all filtering paths
        data.c.execute("SELECT articleid FROM interactions WHERE userid = %s", (userid,))
        seen_articles = set(row[0] for row in data.c.fetchall())

        # Step 1: Get 50 candidate articles from FAISS based on user embedding
        candidates = rec.get_recommendations(userid, num_recommendations=50)
        
        # Filter out seen articles from candidates
        candidates = [a for a in candidates if a not in seen_articles]
        
        if not candidates:
            # Fallback: return random articles if no candidates
            data.c.execute("SELECT * FROM articles")
            articles = data.c.fetchall()
            news_list = []
            for row in articles:
                if row[attributes['articleid']] not in seen_articles:
                    news_list.append({key: row[value] for key, value in attributes.items()})
            random.shuffle(news_list)
            return {"feed": news_list[:10]}
        
        # Step 2: Build feature matrix for all candidate articles
        X_candidates = []
        article_ids = []
        
        user_features = feat.get_user_category_features(userid)
        
        for article_id in candidates:
            article_features = feat.get_article_features(article_id)
            # Combine user + article features
            combined = {**user_features, **article_features}
            
            # Extract in consistent order (must match training feature names)
            if feature_names:
                feature_vector = [combined.get(f, 0.0) for f in feature_names]
            else:
                # Fallback if no model loaded
                feature_vector = list(combined.values())
            
            X_candidates.append(feature_vector)
            article_ids.append(article_id)
        
        # Step 3: Score with XGBoost model
        if ranker_model and feature_names:
            X_candidates_array = np.array(X_candidates, dtype=np.float32)
            dmatrix = xgboost.DMatrix(X_candidates_array)
            scores = ranker_model.predict(dmatrix)
            
            # Get top 10 by score
            top_indices = np.argsort(scores)[::-1][:10]
            top_articles = [article_ids[i] for i in top_indices]
        else:
            # Fallback: just use first 10 if no model
            top_articles = candidates[:10]
        
        # Step 4: Fetch article details and return
        news_list = []
        for article_id in top_articles:
            data.c.execute("SELECT * FROM articles WHERE articleid = %s", (article_id,))
            row = data.c.fetchone()
            if row:
                news_list.append({key: row[value] for key, value in attributes.items()})
        
        return {"feed": news_list}
    
    except Exception as e:
        # Error fallback - also filter seen articles here
        print(f"Feed error: {e}")
        data.c.execute("SELECT * FROM articles")
        articles = data.c.fetchall()
        news_list = []
        for row in articles:
            if 'seen_articles' in locals() and row[attributes['articleid']] not in seen_articles:
                news_list.append({key: row[value] for key, value in attributes.items()})
        random.shuffle(news_list)
        return {"feed": news_list[:10]}

# Create an ingestion endpoint to accept frontend behavior payloads:
class LogEvent(BaseModel):
    userid: str
    qid: int
    articleid: str
    interaction_type: str
    dwell_time_seconds: float
    clicked_like: bool
    clicked_read_more: bool
    timestamp: str

@app.post("/log-event")
async def log_event(log_event: LogEvent):
    try:
        data.c.execute("INSERT INTO interactions VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", 
                       (log_event.userid, log_event.qid, log_event.articleid, log_event.interaction_type, log_event.dwell_time_seconds, log_event.clicked_like, log_event.clicked_read_more, log_event.timestamp))
        data.conn.commit()
        return {"message": "Event logged successfully"}
    except Exception as e:
        return {"error": str(e)}
    

# build a background function that retrains the model.pkl every 20 minutes using the latest interactions in the database, and saves a new model.pkl

async def background_task_middleware(request: fastapi.Request, call_next):
    response = await call_next(request)
    asyncio.create_task(retrain_model_periodically())
    return response
    
async def retrain_model_periodically():
    while True:
        try:
            print("Retraining model...")
            feature_engineer = FeatureEngine(data)
            X, y, feature_names = feature_engineer.build_training_dataset()
            if len(X) > 0:
                ranker = RankerModel()
                ranker.train(X, y, feature_names)
                with open('important/model.pkl', 'wb') as f:
                    pickle.dump({'model': ranker.model, 'feature_names': feature_names}, f)
                    
                print("Model retrained and saved.")
            else:
                print("Not enough data to retrain model.")
        except Exception as e:
            print(f"Error retraining model: {e}")
        await asyncio.sleep(1200)  # Sleep for 20 minutes (1200 seconds)
