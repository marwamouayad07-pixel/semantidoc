import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=3000)
db = client[os.getenv("DB_NAME")]

db.test.insert_one({"message": "Bonjour MongoDB"})
print(db.test.find_one())
db.test.drop()
print("Connexion OK")