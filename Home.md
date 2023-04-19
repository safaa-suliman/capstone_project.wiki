#  Building a Dog Breed Classifier using Deep Learning

Are you a dog lover who has always wondered what breed of dog you're looking at? Or perhaps you're a deep learning enthusiast looking for a new project to sink your teeth into? Either way, the Dog Breed Classifier is the perfect project for you!

In this project, we built a deep learning model using convolutional neural networks (CNNs) to identify the breed of a dog in an image. We used the TensorFlow backend with Keras, a high-level neural networks API, to create our CNN.

The first step in our project was to gather the necessary data. We used two datasets - one for human faces and one for dog images. The human dataset consisted of 13,000 face images while the dog dataset had over 8,000 images of 133 different dog breeds.

We then preprocessed the data, which involved converting the images to 4D tensors, resizing them to a uniform size, and normalizing the pixel values. We split the dog dataset into training, validation, and testing sets, ensuring that each set had an equal representation of all dog breeds.

With the data ready, we proceeded to build our CNN model. We started with a basic model and gradually added more layers and hyperparameters, tuning them to optimize our model's accuracy. We evaluated our model using the test set and achieved an accuracy of 83.6%.

To improve our model further, we implemented transfer learning using the pre-trained VGG16 model. By freezing the pre-trained layers and training only the last few layers, we achieved an accuracy of 93.8%, a significant improvement over our previous model.



Overall, this project provided an excellent opportunity to explore deep learning and create a practical application of image classification. We learned how to preprocess data, build and optimize a CNN model, and implement transfer learning. This project has many potential extensions, including fine-tuning the model for specific dog breeds or expanding it to recognize other types of animals.


Resources:
The data I used is the data offered by                                   
           	Udacity Data Scientist Nanodegree Program - https://www.udacity.com/course/data-scientist-nanodegree--nd025.                                 
	       The workspace is also the Udacity Data Scientist Nanodegree Program workspace.                                                             
          Some references for libraries and models used:                                                   
	     OpenCV Library - https://opencv.org/                                                                    
	    TensorFlow Library - https://www.tensorflow.org/                                                                                                                                            
	Keras Library - https://keras.io/                                                                             
	ResNet50 model - https://arxiv.org/abs/1512.03385                                                                      
	Xception model - https://arxiv.org/abs/1610.02357                                                               
	VGG16 model - https://arxiv.org/abs/1409.1556                                                      


### for more details you can referee to the full project report available here https://github.com/safaa-suliman/capstone_project/wiki/Write-an-Algorithm-for-a-Dog-Identification-App





