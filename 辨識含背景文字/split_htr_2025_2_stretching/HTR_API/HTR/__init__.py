from flask import Flask


app = Flask(__name__)
app.config["DEBUG"] = True

from HTR import Controllers
from HTR import Models