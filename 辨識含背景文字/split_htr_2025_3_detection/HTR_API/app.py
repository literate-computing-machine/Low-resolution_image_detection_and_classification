from HTR import app
from HTR.Models.recognition import predict, MyEnsemble
import os
print("Current working directory:", os.getcwd())
app.run(debug=False, host='0.0.0.0', port=5001)
