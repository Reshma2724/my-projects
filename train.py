# ============================================================
#  College Chatbot v2 - train.py
#  Preprocessing + Neural Network Training
# ============================================================

import json
import pickle
import random
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

lemmatizer   = WordNetLemmatizer()
ignore_chars = ['?', '!', '.', ',', "'", '"']

with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

words, classes, documents = [], [], []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
    if intent['tag'] not in classes:
        classes.append(intent['tag'])

words   = sorted(set([lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_chars]))
classes = sorted(set(classes))

pickle.dump(words,   open('words.pkl',   'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

print(f"âœ… Vocabulary : {len(words)} words")
print(f"âœ… Intents    : {len(classes)} â†’ {classes}")
print(f"âœ… Patterns   : {len(documents)}")

training = []
output_empty = [0] * len(classes)

for doc_words, tag in documents:
    bag = []
    doc_words = [lemmatizer.lemmatize(w.lower()) for w in doc_words]
    for w in words:
        bag.append(1 if w in doc_words else 0)
    output_row = list(output_empty)
    output_row[classes.index(tag)] = 1
    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training, dtype=object)
train_X  = np.array(list(training[:, 0]))
train_y  = np.array(list(training[:, 1]))

model = Sequential([
    Dense(256, input_shape=(len(train_X[0]),), activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64,  activation='relu'),
    Dense(len(train_y[0]), activation='softmax')
])

sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
model.summary()

print("\nðŸš€ Training...\n")
model.fit(train_X, train_y, epochs=300, batch_size=5, verbose=1)

model.save('model.h5')
print("\nâœ… Training complete! model.h5, words.pkl, classes.pkl saved.")


