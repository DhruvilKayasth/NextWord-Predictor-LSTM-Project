# 🧠 NextWord AI – LSTM-Based Next Word Prediction

An AI-powered **Next Word Prediction System** built using Long Short-Term Memory (LSTM) neural networks, TensorFlow, Keras, and Streamlit.

NextWord AI predicts the next words based on user-provided text using a trained LSTM model. It demonstrates how deep learning and Natural Language Processing (NLP) can be used to understand sequential text patterns and generate text continuations.

## 🚀 Project Overview

NextWord AI is a deep learning application designed to predict upcoming words in a sequence of text.

The application takes a user's input sentence, processes it using a trained tokenizer, and passes the numerical sequence to an LSTM neural network. The model predicts the next word, which is then appended to the input sequence. This process repeats to generate multiple predicted words.

The project combines model development with an interactive Streamlit web interface, making the trained deep learning model accessible through a user-friendly application.

## ✨ Key Features

- **LSTM-Based Prediction:** Uses Long Short-Term Memory networks to learn sequential text patterns.
- **Next Word Generation:** Predicts upcoming words based on the given input text.
- **Iterative Text Prediction:** Generates multiple words by repeatedly feeding predictions back into the model.
- **Tokenizer Integration:** Converts text into numerical sequences using a fitted tokenizer.
- **Sequence Padding:** Prepares input sequences according to the model's required input length.
- **Interactive Web Interface:** Provides a Streamlit-based interface for text input and prediction.
- **Pretrained Model Loading:** Uses an already trained model without retraining during application execution.

## 🛠️ Technologies & Tools Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Building and loading the LSTM model |
| LSTM | Sequential text prediction |
| NumPy | Numerical operations |
| Pickle | Saving and loading tokenizer and sequence configuration |
| Streamlit | Interactive web application |
| Google Colab | Model training and experimentation |
| Git & GitHub | Version control and project hosting |

## 🧠 Understanding LSTM

Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network (RNN) designed to learn long-term dependencies in sequential data.

Unlike traditional neural networks, LSTM networks maintain information from previous time steps using an internal memory mechanism.

For next-word prediction, LSTM learns relationships between words from training sequences and uses the learned patterns to predict what word may come next.

### Why LSTM?

- Designed to process sequential data.
- Maintains information from previous words.
- Helps address the vanishing gradient problem associated with traditional RNNs.
- Useful for NLP applications such as text generation and language modeling.

## ⚙️ How the Application Works

The application follows this workflow:

1. **User Input:** The user enters a starting sentence.
2. **Tokenization:** The tokenizer converts the input text into numerical tokens.
3. **Sequence Preparation:** The input is padded to match the model's expected sequence length.
4. **LSTM Prediction:** The trained model predicts the next token.
5. **Word Conversion:** The predicted token is converted back into its corresponding word.
6. **Iterative Generation:** The predicted word is appended to the input sequence, and the process repeats.
7. **Final Output:** The application displays the generated text continuation.

## 🔄 Project Workflow

```text
        User Input Text
               |
               v
       Text Tokenization
               |
               v
       Sequence Padding
               |
               v
       Trained LSTM Model
               |
               v
        Next Token Prediction
               |
               v
        Token to Word
               |
               v
       Append Predicted Word
               |
               v
       Repeat Prediction
               |
               v
       Generated Text Output
```

## 📂 Project Structure

```text
NextWord-AI/
│
├── app.py                  # Streamlit application
├── lstm_model.h5           # Trained LSTM model
├── tokenizer.pkl           # Fitted text tokenizer
├── max_len.pkl             # Maximum sequence length
├── requirements.txt        # Python dependencies
├── LSTM_Training.ipynb     # Model training notebook
├── README.md               # Project documentation
└── .gitignore              # Git ignored files
```

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/NextWord-AI.git
```

### 2. Navigate to Project Directory

```bash
cd NextWord-AI
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Model Files

The application uses three essential files:

| File | Description |
|---|---|
| `lstm_model.h5` | Trained LSTM neural network |
| `tokenizer.pkl` | Fitted tokenizer used for text-to-sequence conversion |
| `max_len.pkl` | Sequence length configuration used during training |

All three files must be available at the expected paths for the application to load and predict correctly.

## 🎯 Learning Outcomes

Through this project, I explored and implemented:

- Fundamentals of Recurrent Neural Networks.
- Long Short-Term Memory (LSTM) architecture.
- Text preprocessing and tokenization.
- Converting text into numerical sequences.
- Sequence padding for deep learning models.
- Iterative next-word prediction.
- Saving and loading trained deep learning models.
- Integrating a trained ML model with Streamlit.
- Deploying a Python-based AI application.

## 🔮 Future Improvements

- Improve prediction quality through better training data and preprocessing.
- Experiment with different LSTM architectures and hyperparameters.
- Explore temperature-based sampling and other decoding strategies.
- Compare LSTM with GRU and Transformer-based language models.
- Add top-k word prediction with probability scores.
- Improve text generation quality and contextual relevance.

## ⚠️ Current Limitations

This project is an experimental next-word prediction application. Generated text may sometimes lack grammatical correctness or contextual meaning.

Prediction quality depends on the training dataset, vocabulary, model architecture, and preprocessing techniques.

## 🌐 Live Demo

**Try the Application:** [Add Your Streamlit Deployment URL Here]

## 👨‍💻 Author

**Dhruvil**

Information Technology Engineering Student | Software Engineer | AI/ML Enthusiast



---

⭐ If you find this project interesting, consider giving it a star!

**Built with Python, Deep Learning, NLP, TensorFlow, Keras, and Streamlit.**

## 🌐 Live Demo

**Try the Application:** [https://nextword-predictor-07.streamlit.app/]
