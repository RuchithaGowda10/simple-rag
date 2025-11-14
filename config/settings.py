from dotenv import load_dotenv
import os
load_dotenv() # reads .env into os.environ
MODEL_NAME = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")