"""Force the dev DB and a local Mongo URL BEFORE any app module (and thus Settings) is
imported. The functions under test are pure or stubbed, and env vars take priority over
the .env file, so tests can never point at the real cluster."""
import os

os.environ["APP_ENV"] = "dev"
os.environ["MONGO_URL"] = "mongodb://localhost:27017"
