from flask import Flask


app = Flask(__name__)
app.config["DEBUG"] = True

# from SPLIT import Controllers
from . import Controllers
from SPLIT import Models