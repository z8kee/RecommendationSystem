import faiss
import numpy as np
import sqlite3
import os
import pickle
from database import Database
from hashlib import md5
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from collections import defaultdict

class RecommendationEngine:
    def __init__(self, embedding_path=None):
        """
        Initialize the recommendation engine.
        Load entity embeddings and create article embeddings from text.
        """
        self.db = Database()
        self.embedding_dict = {}
        self.embedding_dim = 100  # Match the entity embedding dimension
        self.index = None
        self.article_ids = []
        self.article_embeddings = {}
        
        if embedding_path is None:
            embedding_path = "important/entity_embedding.vec"
        
        self._load_entity_embeddings(embedding_path)
        self._create_article_embeddings()
        self._build_faiss_index()
    
    def _load_entity_embeddings(self, path):
        """Load entity embeddings from .vec file"""
        print(f"Loading entity embeddings from {path}...")
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    parts = line.strip().split()
                    if len(parts) > 1:
                        entity_id = parts[0]
                        embedding = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                        self.embedding_dict[entity_id] = embedding
                        
                        if i % 50000 == 0:
                            print(f"  Loaded {i} embeddings...")
        except FileNotFoundError:
            print(f"ERROR: Embedding file not found at {path}")
            raise
        
        print(f"Loaded {len(self.embedding_dict)} entity embeddings with dimension {self.embedding_dim}")
    
    def _text_to_embedding(self, text):
        """Convert article text to a deterministic embedding using hash-based approach"""
        if not text:
            return np.random.randn(self.embedding_dim).astype(np.float32) * 0.1
        
        # Use MD5 hash to generate pseudo-random but deterministic values
        hash_obj = md5(text.encode())
        hash_bytes = hash_obj.digest()
        
        # Create embedding from hash bytes
        embedding = np.frombuffer(hash_bytes, dtype=np.uint8)
        # Repeat/tile to get desired dimension
        embedding = np.tile(embedding, (self.embedding_dim // len(embedding) + 1))[:self.embedding_dim]
        # Normalize to [-1, 1] range
        embedding = (embedding.astype(np.float32) / 128.0) - 1.0
        
        return embedding.astype(np.float32)
    
    def _create_article_embeddings(self):
        """Create embeddings for articles from their text (title + abstract)"""
        print("Creating article embeddings from text...")
        self.db.c.execute("SELECT articleid, title, abstract FROM articles")
        articles = self.db.c.fetchall()
        
        for article_id, title, abstract in articles:
            # Combine title and abstract for embedding
            text = f"{title} {abstract}" if abstract else title
            embedding = self._text_to_embedding(text)
            self.article_embeddings[article_id] = embedding
        
        print(f"Created embeddings for {len(self.article_embeddings)} articles")
    
    def _build_faiss_index(self):
        """Build FAISS index from article embeddings"""
        print("Building FAISS index...")
        
        embeddings_list = []
        self.article_ids = []
        
        for article_id, embedding in self.article_embeddings.items():
            embeddings_list.append(embedding)
            self.article_ids.append(article_id)
        
        if len(embeddings_list) == 0:
            print("ERROR: No article embeddings found!")
            return
        
        embeddings_array = np.array(embeddings_list, dtype=np.float32)
        print(f"Indexing {len(embeddings_array)} articles with {self.embedding_dim} dimensions")
        
        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings_array)
        print("FAISS index built successfully")
    
    def get_user_vector(self, userid):
        """
        Create a user vector from their reading/interaction history.
        Uses the mean of embeddings from articles they interacted with.
        """
        # Get all articles the user interacted with
        self.db.c.execute("""
            SELECT DISTINCT articleid FROM interactions 
            WHERE userid = ?
        """, (userid,))
        
        interactions = self.db.c.fetchall()
        if not interactions:
            print(f"User {userid} has no interaction history")
            return None
        
        # Collect embeddings for interacted articles
        user_embeddings = []
        for (article_id,) in interactions:
            if article_id in self.article_embeddings:
                user_embeddings.append(self.article_embeddings[article_id])
        
        if not user_embeddings:
            print(f"User {userid} has no embeddings for their interactions")
            return None
        
        # Create user vector as mean of interacted articles
        user_vector = np.mean(user_embeddings, axis=0).astype(np.float32)
        print(f"Created user vector for {userid} from {len(user_embeddings)} interactions")
        return user_vector
    
    def get_recommendations(self, userid, num_recommendations=50):
        """
        Get top N recommended articles for a user using FAISS.
        """
        if self.index is None:
            print("ERROR: FAISS index not initialized")
            return []
        
        user_vector = self.get_user_vector(userid)
        if user_vector is None:
            print(f"Cannot generate recommendations for {userid}")
            return []
        
        # Reshape for FAISS query
        query_vector = user_vector.reshape(1, -1)
        
        # Search in FAISS
        distances, indices = self.index.search(query_vector, num_recommendations)
        
        # Map indices back to article IDs
        recommendations = []
        for idx in indices[0]:
            if idx < len(self.article_ids):
                recommendations.append(self.article_ids[idx])
        
        print(f"Generated {len(recommendations)} recommendations for user {userid}")
        return recommendations


class FeatureEngine:
    """
    Extract and engineer features from raw interaction data for ML model training.
    Creates user preferences, article statistics, and combined feature vectors.
    """
    def __init__(self, db: Database):
        self.db = db
        self.user_category_stats = defaultdict(lambda: defaultdict(list))
        self.article_stats = {}
        self.all_categories = set()
        self.categories = {'finance': 0, 'travel': 1, 'weather': 2, 'autos': 3, 'music': 4, 'entertainment': 5, 'news': 6, 'foodanddrink': 7, 'lifestyle': 8, 'tv': 9, 'movies': 10, 'sports': 11, 'video': 12, 'health': 13}
        self._extract_category_affinities()
        self._compute_article_stats()
    
    def _extract_category_affinities(self):
        """
        Extract user affinity scores for each category based on:
        - Dwell time (0-1 normalized)
        - Click-throughs (0.5 each)
        - Likes (0.8 each)
        """
        print("Extracting user category affinities...")
        
        self.db.c.execute("""
            SELECT u.userid, a.category, 
                   COUNT(*) as interactions,
                   SUM(i.dwell_time_seconds) as total_dwell,
                   SUM(CASE WHEN i.clicked_read_more THEN 1 ELSE 0 END) as clicks,
                   SUM(CASE WHEN i.clicked_like THEN 1 ELSE 0 END) as likes
            FROM interactions i
            JOIN users u ON i.userid = u.userid
            JOIN articles a ON i.articleid = a.articleid
            GROUP BY u.userid, a.category
        """)
        
        for userid, category, interactions, total_dwell, clicks, likes in self.db.c.fetchall():
            self.all_categories.add(category)
            
            # Normalize dwell time (assume max meaningful dwell is 300 seconds)
            dwell_score = min((total_dwell or 0) / 300.0, 1.0)
            click_score = (clicks or 0) * 0.5
            like_score = (likes or 0) * 0.8
            
            # Combine into affinity score (weighted average)
            affinity = (dwell_score * 0.4 + click_score * 0.3 + like_score * 0.3)
            
            self.user_category_stats[userid][category].append(affinity)
    
    def get_user_category_features(self, userid):
        """
        Get user affinity scores for all categories.
        Returns a dict of category -> affinity_score (0-1)
        """
        features = {}
        for category in self.all_categories:
            affinity_scores = self.user_category_stats[userid].get(category, [])
            if affinity_scores:
                # Average of all interactions in this category
                features[f"user_{category}_affinity"] = np.mean(affinity_scores)
            else:
                features[f"user_{category}_affinity"] = 0.0
        
        return features
    
    def _compute_article_stats(self):
        """
        Compute click-through rates and engagement stats per article.
        """
        print("Computing article statistics...")
        
        self.db.c.execute("""
            SELECT 
                a.articleid,
                a.category,
                COUNT(*) as total_views,
                SUM(CASE WHEN i.clicked_read_more THEN 1 ELSE 0 END) as clicks,
                SUM(CASE WHEN i.clicked_like THEN 1 ELSE 0 END) as likes,
                AVG(i.dwell_time_seconds) as avg_dwell
            FROM articles a
            LEFT JOIN interactions i ON a.articleid = i.articleid
            GROUP BY a.articleid
        """)
        
        for row in self.db.c.fetchall():
            article_id, category, views, clicks, likes, avg_dwell = row
            
            ctr = (clicks or 0) / max(views or 1, 1)
            like_rate = (likes or 0) / max(views or 1, 1)
            
            self.article_stats[article_id] = {
                'category': category,
                'views': views or 0,
                'clicks': clicks or 0,
                'likes': likes or 0,
                'ctr': ctr,
                'like_rate': like_rate,
                'avg_dwell': avg_dwell or 0.0
            }
    
    def get_article_features(self, article_id):
        """Get static features for an article"""
        stats = self.article_stats.get(article_id, {
            'category': 'unknown',
            'views': 0,
            'ctr': 0.0,
            'like_rate': 0.0,
            'avg_dwell': 0.0
        })
        
        return {
            'article_ctr': float(stats['ctr']),
            'article_like_rate': float(stats['like_rate']),
            'article_avg_dwell': min(float(stats['avg_dwell']) / 100.0, 1.0),  # Normalize
            'article_views': min(float(stats['views']) / 100.0, 1.0),  # Normalize
            'article_category': float(self.categories.get(stats['category'], 0))
        }
    
    def build_training_dataset(self):
        """
        Build training dataset with user-article pairs and engagement labels.
        """
        print("Building training dataset...")
        
        X = []
        y = []
        
        # Get all interactions (positive examples)
        self.db.c.execute("""
            SELECT i.userid, i.articleid, 
                   (CASE WHEN i.clicked_read_more OR i.clicked_like THEN 1 ELSE 0 END) as engaged
            FROM interactions i
        """)
        
        feature_names = None
        
        for userid, article_id, engaged in self.db.c.fetchall():
            user_features = self.get_user_category_features(userid)
            article_features = self.get_article_features(article_id)
            
            # Combine features
            combined = {**user_features, **article_features}
            
            if feature_names is None:
                feature_names = list(combined.keys())
            
            # Extract values in consistent order
            feature_vector = [combined[f] for f in feature_names]
            X.append(feature_vector)
            y.append(engaged)
        
        print(f"Built dataset with {len(X)} samples, {len(feature_names)} features")
        return np.array(X), np.array(y), feature_names


class RankerModel:
    """
    Learning-to-Rank model using XGBoost to predict user engagement.
    """
    def __init__(self):
        self.model = None
        self.feature_names = None
    
    def train(self, X, y, feature_names):
        """
        Train XGBoost LTR model.
        """
        print("Training XGBoost LTR model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create DMatrix for XGBoost
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)
        
        # XGBoost parameters for ranking
        params = {
            'objective': 'rank:ndcg',  # Use NDCG for ranking
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'seed': 42,
            'eval_metric': 'ndcg@10'
        }
        
        # Train model
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            evals=[(dtrain, 'train'), (dtest, 'test')],
            early_stopping_rounds=10,
            verbose_eval=10
        )
        
        self.feature_names = feature_names
        
        # Evaluate
        y_pred = self.model.predict(dtest)
        test_ndcg = ndcg_score(y_test.reshape(1, -1), y_pred.reshape(1, -1))
        print(f"Final Test NDCG Score: {test_ndcg:.4f}")
        print(f"Test accuracy: {(y_pred > 0.5).mean()}")
        return self.model
    
    def predict(self, X):
        """Predict engagement probability"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        dmatrix = xgb.DMatrix(X)
        return self.model.predict(dmatrix)
    
    def save(self, filepath='important/model.pkl'):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names
            }, f)
        
        print(f"Model saved to {filepath}")
    
    def load(self, filepath='important/model.pkl'):
        """Load model from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_names = data['feature_names']
        
        print(f"Model loaded from {filepath}")

    def find_feature_importance(self):
        """Print feature importance from the trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        importance = self.model.get_score(importance_type='weight')
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        print("Feature Importance:")
        for feature, score in sorted_importance:
            print(f"{feature}: {score}")
if __name__ == "__main__":
    f = int(input("Enter 1 to run recommendation engine test, 2 to build features and train model: "))
    engine = RecommendationEngine()
    if f == 1:  
        # Get all users from database
        engine.db.c.execute("SELECT DISTINCT userid FROM interactions")
        users = engine.db.c.fetchall()
        
        if users:
            # Test with first user
            test_user = users[0][0]
            print(f"\n=== Testing with user: {test_user} ===")
            
            recommendations = engine.get_recommendations(test_user, num_recommendations=50)
            print(f"\nTop 50 recommendations for {test_user}:")
            print(recommendations)
        else:
            print("No users with interactions found. Register a user and interact with articles first.")
    elif f == 2:  
        feature_engineer = FeatureEngine(engine.db)
        X, y, feature_names = feature_engineer.build_training_dataset()
        
        if len(X) > 0:
            print(f"\nFeature names: {feature_names}")
            
            # Train ranker model
            ranker = RankerModel()
            ranker.train(X, y, feature_names)
            
            # Save model
            ranker.save('model.pkl')
            
            print("\n" + "="*60)
            print("Model training complete! Saved to model.pkl")
            print("="*60)
            2
            ranker.find_feature_importance()
            print("\n" + "="*60)
        else:
            print("Insufficient training data. Need at least some user interactions.")    
    engine.db.close_db()