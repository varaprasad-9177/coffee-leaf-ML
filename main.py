from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from PIL import Image
import os
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from PIL import Image
import numpy as np
import re
import os
import urllib.request
from flask import Flask, flash, request, redirect, url_for, render_template
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import numpy as np
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.tree import DecisionTreeClassifier
import joblib
import PIL
UPLOAD_FOLDER = 'static/uploads/'



app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Change this to your secret key (can be anything, it's for extra protection)
app.secret_key = '1a2b3c4d5e'



ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'gif'])
class_names = ['Apple___Black_rot', 'Cherry_(including_sour)___Powdery_mildew', 'Corn_(maize)___Common_rust_', 'Grape___Black_rot', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Pepper,_bell___Bacterial_spot', 'Potato___Early_blight', 'Potato___Late_blight', 'Strawberry___Leaf_scorch', 'Tomato___Bacterial_spot', 'Tomato___Early_blight']
image_size = (300, 300)
def allowed_file(filename):
	return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# http://localhost:5000/pythinlogin/home - this will be the home page, only accessible for loggedin users
@app.route('/')
def home():
    # Check if user is loggedin
        
        # User is loggedin show them the home page
    return render_template('index.html')
    # User is not loggedin redirect to login page

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/recommendation')
def recommendation():
    return render_template('recommendation.html')
@app.route('/home')
def home1():
    # Check if user is loggedin
        
        # User is loggedin show them the home page
    return render_template('home.html')
    # User is not loggedin redirect to login page


from skimage import feature


# Rest of your code...


def extract_features(segmented_image):
    if segmented_image.ndim == 2:
        segmented_image = cv2.cvtColor(segmented_image, cv2.COLOR_GRAY2BGR)

    # Color histogram
    hist = cv2.calcHist([segmented_image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    
    # GLCM texture features
    gray = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2GRAY)
    glcm = feature.greycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = feature.greycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = feature.greycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = feature.greycoprops(glcm, 'homogeneity')[0, 0]
    energy = feature.greycoprops(glcm, 'energy')[0, 0]
    correlation = feature.greycoprops(glcm, 'correlation')[0, 0]
    
    # Combine the features into a feature vector
    features = np.concatenate((hist, [contrast, dissimilarity, homogeneity, energy, correlation]))
    
    return features

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)
    file = request.files['file']
    print(file)
    if file.filename == '':
        flash('No image selected for uploading')
        return redirect(request.url)
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        print(path)
		# Load the input image
        input_image = Image.open(path)
		# Load the saved scaler from file
        scaler = joblib.load('scaler.pkl')

		# Assuming you have the input image stored in a variable called 'input_image'
		# Preprocess the input image
        input_image = input_image.resize(image_size)  # Resize the image
        input_image = np.array(input_image).flatten()  # Flatten the resized image into a 1D array

		# Normalize the input image using the fitted scaler
        input_image = scaler.transform([input_image])

		# Load the saved model from file
        clf = joblib.load('coffee_model.pkl')

		# Make predictions using the input image
        predictions = clf.predict(input_image)
        disease=""

		# Display the predictions
        for prediction in predictions:
            if prediction == 1:
                disease='Disease'
            else:
                disease='Healthy'
        
        if disease=="Healthy":
             return render_template('home.html',res=0, aclass=disease)
        else:
            input_image = Image.open(path)
		# Load the saved scaler from file
            scaler = joblib.load('scaler1.pkl')

		# Assuming you have the input image stored in a variable called 'input_image'
		# Preprocess the input image
            input_image = input_image.resize(image_size)  # Resize the image
            input_image = np.array(input_image).flatten()  # Flatten the resized image into a 1D array

		# Normalize the input image using the fitted scaler
            input_image = scaler.transform([input_image])

		# Load the saved model from file
            clf = joblib.load('coffee_disease_model.pkl')

		# Make predictions using the input image
            predictions = clf.predict(input_image)
            print("predictions",predictions)
            class_labels = {0: 'miner', 1: 'rust', 2: 'phoma'}
            predicted_class = class_labels[predictions[0]]

            #Display the predicted class
            print('Predicted class:', predicted_class)
        return render_template('home.html', res=1,aclass=disease,predicted_class=predictions)

@app.route('/analyze',methods=["POST"])
def analyze():
	if request.method == 'POST':
		region = request.form['region']
		Age = request.form['Age']
		OC = request.form['OC']
		P = request.form['p']
		k =request.form['k']
		ph = request.form['ph']
		zone = request.form['zone']
		zone = request.form['month']
		year = request.form['year']
	
	
		sample_data = [region,Age,OC,P,k,ph,zone,zone,year]
		clean_data = [float(i) for i in sample_data]
		ex1 = np.array(clean_data).reshape(1,-1)

		data = pd.read_excel(r'Original Agronomic Dataset 2008-2020.xlsx')
		data.drop(data[data['%OC']>4.6].index,inplace=True)#>3.91
		data.drop(data[data['%OC']<0.4].index,inplace=True)
		data.drop(data[data['P']>136].index,inplace=True)#136
		data.drop(data[data['pH']>7.0].index,inplace=True)
		data.drop(data[data['pH']<4.3].index,inplace=True)
		data.drop(data[data['K']>797].index,inplace=True)#797
		data.drop(data[data['Yield']>900.0].index,inplace=True)
		data.drop(data[data['Age']>65].index,inplace=True)
		data=data.dropna()
		X=data.iloc[:,:-1]
		y=data.iloc[:,-1]

		from sklearn.model_selection import train_test_split
		from sklearn.linear_model import LinearRegression
		X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=False)

		lnr = LinearRegression()
		lnr.fit(X_train, y_train)





		result=lnr.predict(ex1)

            
					
	return render_template('recommendation.html',res=1,class1=result)

        
@app.route('/display/<filename>')
def display_image(filename):
	#print('display_image filename: ' + filename)
	return redirect(url_for('static', filename='uploads/' + filename), code=301)

    
if __name__ =='__main__':
	app.run()
