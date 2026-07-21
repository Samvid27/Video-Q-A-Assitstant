#  Video Q&A Assistant

An AI-powered application that transcribes YouTube videos and lets you ask questions about their content. Built entirely using free and open-source tools, it combines speech recognition, Retrieval-Augmented Generation (RAG), and large language models to provide accurate, grounded answers instead of hallucinations.

---

##  Features

*  **YouTube Video Transcription**

  * Paste a YouTube URL to automatically extract the audio and generate a transcript.

*  **Video Summarization**

  * Generate a concise summary of the video's key points.

*  **Question Answering**

  * Ask natural language questions about the video.
  * Answers are retrieved from the transcript using RAG, ensuring they are based on the video's actual content.

*  **Confidence Scores**

  * Displays transcription confidence for each transcript segment.
  * Shows retrieval similarity scores so users can judge how reliable each answer is.

---

##  How It Works

The application follows the pipeline below:

1. **Extract Audio**

   * Downloads audio from a YouTube video using `yt-dlp`.

2. **Speech-to-Text**

   * Uses `faster-whisper` to generate an accurate transcript locally on CPU.

3. **Chunking & Embedding**

   * Splits the transcript into smaller chunks.
   * Converts each chunk into embeddings using `sentence-transformers`.

4. **Retrieval-Augmented Generation (RAG)**

   * Retrieves the most relevant transcript chunks for a user's question.
   * Sends only the relevant context to the language model.

5. **Answer Generation**

   * Uses the Cerebras API to generate concise, context-aware answers grounded in the retrieved transcript.

---

##  Tech Stack

| Component                | Technology              |
| ------------------------ | ----------------------- |
| YouTube Audio Extraction | `yt-dlp`                |
| Speech-to-Text           | `faster-whisper`        |
| Embeddings               | `sentence-transformers` |
| Large Language Model     | `Cerebras API`          |
| Web Interface            | `Streamlit`             |

---

##  Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/video-qa-assistant.git
cd video-qa-assistant
```

### 2. Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
CEREBRAS_API_KEY=your_api_key_here
```

### 5. Run the application

```bash
streamlit run app.py
```

---

##  Usage

1. Launch the Streamlit application.
2. Paste a YouTube video URL.
3. Wait for the transcript to be generated.
4. Read the automatically generated summary.
5. Ask questions about the video's content.
6. Review the answer along with its confidence information.

---

##  Why This Project?

Unlike many AI video assistants that rely solely on an LLM, this project uses **Retrieval-Augmented Generation (RAG)** to ensure responses are grounded in the video's transcript.

Key highlights:

*  Local speech-to-text (no cloud transcription required)
*  Accurate transcript-based answers instead of hallucinations
*  Transparent confidence metrics for both transcription and retrieval
*  Built entirely with free-tier and open-source tools
*  Runs on CPU (GPU not required)

---

##  Project Structure

```text
.
├── app.py
├── requirements.txt
├── .env
├── transcript/
├── embeddings/
└── README.md
```

---

##  Notes

* CPU-only transcription is supported, though longer videos will take more time to process.
* The application uses the free tier of the Cerebras API for summarization and question answering.
* No paid APIs are required to run the project.

---

This project is licensed under the MIT License.

---

⭐ If you found this project useful, consider giving the repository a star!
