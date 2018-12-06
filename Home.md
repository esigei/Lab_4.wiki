# **INTRODUCTION**
This lab focused on application of various models of deep learning. This lab specifically involves implementing different models of neural network namely: Convolutional neural network (CNN), Renal neural network (RNN) and Long short-term memory model (LSTM). We will be comparing the performance based on accuracy of RNN/CNN model given same dataset and we will also focus on image classification using CNN.
## **Objectives**
The objective of this lab is as outlined in the assignment sheet below:
*  Implement the text classification with CNN model, with a new dataset which is not used in the class
* Implement the text classification with RNN/LSTM model, with a new dataset which is not used in the class
* Compare the results of CNN and RNN/LSTM models, for the text classification (same dataset for 2 models to compare) and describe, which model is best for the text classification based on your results
* Implement the image classification with CNN model, with a new dataset which is not used in the class (E.g. CIFAR 10 dataset)
## **APPROACHES AND METHODS**
### **Task1**
In this task I used the dress data set from UCI machine learning data library. The dataset has several attributes of dress and a recommendation based on these attributes. For this case I chose one class of attribute; the style of the dress as my feature and recommendation as the target. We read the data into pandas’ data frame, split into test and training set in the ratio 20:80 respectively. Created a sequential model and added a 1-dimensional convolution neural net model. We then fitted the model with training sets and validate with test set. We measured the accuracy. 
```import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation
from keras.layers import Embedding
from keras.layers import LSTM
from keras.layers import Conv1D, MaxPooling1D
# reading my data file into a data frame
dataset = pd.read_csv('dress.csv')

X = dataset.iloc[:,1] # my features describe the style of the dress
y = dataset.iloc[:,13] # target / recommendation of a dress either 0 or 1
X=pd.get_dummies(X) # Encoding my text data/features
# splitting the data into training and test set
from sklearn.model_selection import train_test_split
# Split in ratio of 20:80 for test and training respectively
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)
# Initializing my model parameters
embedding_size = 128
# Convolution
kernel_size = 5
filters = 64
pool_size = 4

# LSTM
lstm_output_size = 30

# Training
batch_size = 30
epochs = 2
max_features=500
# Creating a sequential model and feeding my data into the model
model = Sequential() # Instance of sequential model
model.add(Embedding(max_features, embedding_size, input_length=13))
model.add(Dropout(0.25))
model.add(Conv1D(filters,
                 kernel_size,
                 padding='valid',
                 activation='sigmoid',
                 strides=1))
model.add(MaxPooling1D(pool_size=pool_size))
model.add(LSTM(lstm_output_size))
model.add(Dense(1))
model.add(Activation('sigmoid'))
# Mininize loss and evaluate model's accuracy
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])
# Fitting the model using training data and validating using test data
model.fit(X_train, y_train,
          batch_size=batch_size,
          epochs=epochs,
          validation_data=(X_test, y_test))
score, acc = model.evaluate(X_test, y_test, batch_size=batch_size)
print('Test score:', score)
print('Test accuracy:', acc)```
### **Task 2**
In this task we followed the steps as outlined in task one, reading data, splitting it and transforming/ encoding my text data using pandas get dummies method, then splitting it into test and training. The only difference is ,we used RNN model instead of CNN.

`import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation, LSTM
from keras.layers import Embedding
from keras.layers import SimpleRNN
# Reading the data into file
dataset = pd.read_csv('dress.csv')

X = dataset.iloc[:,1] # Style of the dress attributes
y = dataset.iloc[:,13] # Recommendation base on attribute
X=pd.get_dummies(X) # Encoding my text data using the pandas get dummies method
# Splitting the data into training and test data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

embedding_size = 128
# Training
batch_size = 30
epochs = 2
max_features=600
# RNN model
model = Sequential()
model.add(Embedding(max_features, embedding_size, input_length=13))
model.add(Dropout(0.25))
model.add(SimpleRNN(64))
model.add(Dense(1))
model.add(Activation('sigmoid'))

model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])
print('Train...')
model.fit(X_train, y_train,
          batch_size=batch_size,
          epochs=epochs,
          validation_data=(X_test, y_test))
score, acc = model.evaluate(X_test, y_test, batch_size=batch_size)
print('Test score:', score)
print('Test accuracy:', acc) `

###**Task 3**
Based on the same number of filters and activation, optimizer, RNN model produced a slightly better accuracy. CNN model produced 64 percent accuracy while RNN produced a 64.99 Percent accuracy. Both models produced almost equal test scores
### **Task 4**
In this task I use some dummy data a collection of faces of cats and dogs. I transformed the images and reshape it so that fits on to the model well. I then created a different image of the dog and used the model to predict if its dog or a cat.
`from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from keras.layers import Dense
import numpy as np
from keras.preprocessing import image
from keras.preprocessing.image import ImageDataGenerator
# Reading my images, transforming and reshaping to fit into the model.
traingenerate = ImageDataGenerator(rescale = 1./255)
testgenerate = ImageDataGenerator(rescale = 1./255)
training = traingenerate.flow_from_directory('mytraining',target_size = (64, 64),batch_size = 32,class_mode = 'binary')
test = testgenerate.flow_from_directory('mytesting',target_size = (64, 64),batch_size = 32,class_mode = 'binary')
# Reading my test image and reshaping it
testimage = image.load_img('dog.jpg', target_size = (64, 64))
testimage = image.img_to_array(testimage)
testimage = np.expand_dims(testimage, axis = 0)

# Creating a Sequential model
model = Sequential()
# adding 2 Dimensional convolutional neural nets layers
model.add(Conv2D(32, (3, 3), input_shape = (64, 64, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2))) # pool a max value in a 2x2 matrix
model.add(Conv2D(32, (3, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(Flatten())
# Adding fully connected layers, first with rectifier activation and the next sigmoid
model.add(Dense(units = 128, activation = 'relu'))
model.add(Dense(units = 1, activation = 'sigmoid'))
# Minimize loss measure the model accuracy
model.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
# Fitting model on training
model.fit_generator(training,steps_per_epoch=100,epochs=2,validation_data=test,validation_steps=10)
# making prediction on wether the input image is a dog or cat
predict_image = model.predict(testimage)
if predict_image[0][0] == 1:
    prediction = 'dog'
    print("Image is for dog")
else:
    prediction = 'cat'
    print("Image is for cat") `


