import csv, os
from datetime import datetime
from dotenv import load_dotenv
import psycopg2

attributes = {'articleid': 0, 'category': 1, 'subcategory': 2, 'title': 3, 'abstract': 4, 'url': 5}
#just test {'finance', 'travel', 'weather', 'autos', 'music', 'entertainment', 'news', 'foodanddrink', 'lifestyle', 'tv', 'movies', 'sports', 'video', 'health'}
load_dotenv()

class Database:
    def __init__(self):
        conn_str = os.getenv('DATABASE_URL')
        if not conn_str:
            raise RuntimeError('DATABASE_URL environment variable is required')

        self.conn = psycopg2.connect(conn_str)
        self.c = self.conn.cursor()
        self.create_db()

    # retrieve news from news.tsv, only retrieve the first 6 categories (articleid, category, subcategory, title, abstract, url) and return a list of news articles with these attributes. Each news article should be represented as a list of the 6 attributes.
    def retrieve_news(self, amount):
        news_list = []

        with open('important/news.tsv', 'r', encoding='utf-8', errors='replace', newline='') as f:
            reader = csv.reader(f, delimiter='\t')
            # skip header row if present
            try:
                header = next(reader)
            except StopIteration:
                return news_list

            for row in reader:
                if len(news_list) >= amount:
                    break
                news_list.append([
                    row[attributes['articleid']],
                    row[attributes['category']],
                    row[attributes['subcategory']],
                    row[attributes['title']],
                    row[attributes['abstract']],
                    row[attributes['url']]
                ])

        return news_list

    #create a database
    def create_db(self):
        self.c.execute('''CREATE TABLE IF NOT EXISTS articles
                        (articleid TEXT PRIMARY KEY, category TEXT, subcategory TEXT, title TEXT, abstract TEXT, url TEXT)''')
        self.c.execute('''CREATE TABLE IF NOT EXISTS users
                        (userid TEXT PRIMARY KEY, age INTEGER, gender TEXT, passhash TEXT, timecreated TEXT)''')
        self.c.execute('''CREATE TABLE IF NOT EXISTS interactions
                        (userid TEXT, qid INTEGER, articleid TEXT, interaction_type TEXT, dwell_time_seconds FLOAT, clicked_like BOOLEAN, clicked_read_more BOOLEAN, timestamp TEXT, FOREIGN KEY(userid) REFERENCES users(userid), FOREIGN KEY(articleid) REFERENCES articles(articleid))''')
        
        self.conn.commit()

    # extract the first 500-1000 news articles from news.tsv into a postgres database
    def extract_to_db(self, amount):
        news_list = self.retrieve_news(amount)

        for news in news_list:
            self.c.execute("INSERT INTO articles VALUES (%s, %s, %s, %s, %s, %s)", news)

        self.conn.commit()

    def close_db(self):
        self.conn.close()

    def insert_user(self, userid, age, gender, password, timecreated=None):
        passhash = self.encrypt_password(password)
        if timecreated is None:
            timecreated = datetime.now().isoformat()
        self.c.execute("INSERT INTO users VALUES (%s, %s, %s, %s, %s)", (userid, age, gender, passhash, timecreated))
        self.conn.commit()

    def get_user(self, username):
        self.c.execute("SELECT * FROM users WHERE userid = %s", (username,))
        return self.c.fetchone()

    def check_password(self, user, password):
        return user[3] == self.encrypt_password(password)

    def encrypt_password(self, password):
        # convert to binary
        text_bin = ''.join(format(ord(i), '08b') for i in password)
        key_bin = ''.join(format(ord(i), '08b') for i in os.getenv('passwordHASH'))

        # Make sure key is at least as long as text
        while len(key_bin) < len(text_bin):
            key_bin += key_bin[:len(text_bin) - len(key_bin)]

        # Perform XOR operation
        encrypted_bin = ''.join(str(int(text_bit) ^ int(key_bit)) for text_bit, key_bit in zip(text_bin, key_bin))

        # Convert binary back to characters
        encrypted_text = ''.join(chr(int(encrypted_bin[i:i+8], 2)) for i in range(0, len(encrypted_bin), 8))

        return encrypted_text
    

if __name__ == '__main__':
    data = Database()
    data.c.execute("SELECT COUNT(*) FROM articles")
    article_count = data.c.fetchone()[0]
    if article_count == 0:
        data.extract_to_db(1000)
        print("done")
    else:
        print("Database already contains articles")
    data.close_db()
