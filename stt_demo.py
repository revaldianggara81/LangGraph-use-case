import os
import wave
import whisper
from datetime import datetime
import gradio as gr
import array
import numpy as np
from sentence_transformers import SentenceTransformer
import time
import scipy
import oracledb
import uuid
import yaml

# Constants
with open('config.yaml', 'r') as file:
    data = yaml.safe_load(file)

SAMPLE_RATE = data["sample_rate"]
WAV_DIR = data["wav_dir"]
os.makedirs(WAV_DIR, exist_ok=True)

un = data["username"]
cs = data["connection_string"]
pw = data["password"]
wallet_location = data["wallet_location"]

user_id = str(uuid.uuid4())

table_name = data["table_name"]

vector_search_sql = f"""
 SELECT complaint_id, complaint_recommendation, action_1, action_2, action_3, action_4, url
 FROM {table_name}
 ORDER BY VECTOR_DISTANCE(complaint_embedding, :1, EUCLIDEAN)
 FETCH FIRST 3 ROW ONLY
"""
stars_to_number = {
    "⭐️": 1,
    "⭐️⭐️": 2,
    "⭐️⭐️⭐️": 3,
    "⭐️⭐️⭐️⭐️": 4,
    "⭐️⭐️⭐️⭐️⭐️": 5
}
submit_rating_sql =  f"""
    INSERT INTO USER_RATING (
        RATING_ID, COMPLAINT_ID, USER_ID, USER_RATING) VALUES (:1, :2, :3, :4)
    """

def load_emb():
    return SentenceTransformer(data["embedding_model"]) 

def load_stt():
    return whisper.load_model(data["whisper_variant"])

def save_audio(audio: tuple[np.ndarray, int]):
    if audio is None:
        return "No audio recorded.", gr.update(interactive=False)

    sr, data = audio
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    global filename
    filename = f"{WAV_DIR}/recording_{timestamp}.wav"
    scipy.io.wavfile.write(filename, sr, data)
    return f"**Saved: {filename}**", gr.update(interactive=True)

def transcribe():
    start = time.time()
    result = stt_model.transcribe(filename,
                                  language="indonesian",
                                  initial_prompt="IMEI, SIM, Telkomsel, 4G, SMS, 5G, eSIM, CLS, LTE, PUK code, blokir, lemot, HP, PSB, Indihome")
    text_result = result["text"]
    end = time.time()
    inference_time = round(end - start, 2)

    # Durasi audio
    with wave.open(filename, 'rb') as wf:
        audio_duration = round(wf.getnframes() / float(wf.getframerate()), 2)

    transcription_info = f"""
    **Transcription time** = {inference_time}s \n
    **Call duration** = {audio_duration}s \n
    **Real Time Factor (RTF)** = {inference_time/audio_duration:.2f}
    """

    return text_result, transcription_info, gr.update(interactive=True)

def extract_embedding(text):
    return emb_model.encode(text).tolist()
    
def vector_search(input):
    start = time.time()
    with oracledb.connect(user=un, password=pw, dsn=cs, config_dir=wallet_location, wallet_location=wallet_location, wallet_password=pw) as conn:
     with conn.cursor() as cursor:
        embedding = array.array("f", extract_embedding(input))
        cursor.execute(vector_search_sql, [embedding])
        rows = cursor.fetchall()
        columns = [col[0] for col in cursor.description]

        # Convert to list of dicts
        results = [dict(zip(columns, row)) for row in rows]
    end = time.time()
    processing_time = round(end-start, 4)
    processing_time = f"**Processing (vector search) time:** {processing_time:.4f}s"
    url = []
    for i in range (len(results)):
        results[i]["AGENT_HANDLER"] = results[i].pop("ACTION_1")
        results[i]["AGENT_TASK"] = results[i].pop("ACTION_2")
        results[i]["PROBLEM_TYPE"] = results[i].pop("ACTION_3")
        results[i]["PROBLEM_CODE"] = results[i].pop("ACTION_4")
        retrieved_url = results[i]["URL"]
        link = f"[Link to support {i+1}]({retrieved_url})"
        url.append(link)
        results[i].pop("URL")

    return results[0], results[1], results[2], processing_time, url[0], url[1], url[2]

def submit_rating(star, result):
    with oracledb.connect(user=un, password=pw, dsn=cs, config_dir=wallet_location, wallet_location=wallet_location, wallet_password=pw) as conn:
        cursor = conn.cursor()
        rating_id = str(uuid.uuid4())
        rating = stars_to_number[star]
        complaint_id = result["COMPLAINT_ID"]
        insert_data_values = [rating_id, complaint_id, user_id, rating]
        cursor.execute(submit_rating_sql, insert_data_values)
        conn.commit()

def create_ui():
    custom_theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="blue",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_sm,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
    )
    with gr.Blocks(theme=custom_theme, css="""
        .container { max-width: 1000px; margin: auto; }
        .header { text-align: center; margin-bottom: 20px; }
        .header h1 { margin-bottom: 0; }
        .header p { margin-top: 5px; color: #666; }
        .status-box { min-height: 50px; }
        .footer { text-align: center; margin-top: 20px; font-size: 0.8rem; color: #666; }
        .record-btn { background-color: #dc2626 !important; color: white !important; }
        .panel { border: 1px solid #e5e7eb; border-radius: 8px; padding: 20px; margin-bottom: 20px; }
        .panel-header { margin-top: 0; margin-bottom: 5px; font-size: 1.2rem; }
        .caption { font-size: 0.85rem; color: #6b7280; margin-top: 5px; }
    """) as demo:
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group(elem_classes="panel"):
                    gr.Markdown("🎙️ **Input & Record**", elem_classes="panel-header")
                    audio_input = gr.Audio(label="Record Audio", type="numpy")  # Use microphone input
                    status_output = gr.Markdown()
                    transcribe_button = gr.Button(value="Transcribe audio", interactive=False)

            with gr.Column(scale=1.5):
                with gr.Group(elem_classes="panel"):
                    gr.Markdown("📝 **Speech Transcription**", elem_classes="panel-header")
                    transcription_result = gr.Textbox(lines=3, label="Transcription result", placeholder="Speech transcription...")
                    vector_search_button = gr.Button(value="Search in the Database", interactive=False)
                    processing_time_result = gr.Markdown()

                with gr.Group(elem_classes="panel"):
                    gr.Markdown("🗒️ **Similar Problems**", elem_classes="panel-header")


                    with gr.Row(equal_height=True):
                        with gr.Column(scale=2):
                            result_1 = gr.JSON()
                            link_1 = gr.Markdown()
                        with gr.Column(scale=1):
                            rating1_dropdown = gr.Dropdown(
                                choices=["⭐️⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️", "⭐️⭐️", "⭐️"],
                                label="Select a rating",
                                interactive=True,
                                scale=2
                            )
                            submit1_button = gr.Button("Submit Rating", scale=1)
        
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=2):
                            result_2 = gr.JSON()
                            link_2 = gr.Markdown()
                        with gr.Column(scale=1):
                            rating2_dropdown = gr.Dropdown(
                                choices=["⭐️⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️", "⭐️⭐️", "⭐️"],
                                label="Select a rating",
                                interactive=True,
                                scale=2
                            )
                            submit2_button = gr.Button("Submit Rating", scale=1)

                    with gr.Row(equal_height=True):
                        with gr.Column(scale=2):
                            result_3 = gr.JSON()
                            link_3 = gr.Markdown()
                        with gr.Column(scale=1):
                            rating3_dropdown = gr.Dropdown(
                                choices=["⭐️⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️⭐️", "⭐️⭐️⭐️", "⭐️⭐️", "⭐️"],
                                label="Select a rating",
                                interactive=True,
                                scale=2
                            )
                            submit3_button = gr.Button("Submit Rating", scale=1)


        audio_input.change(
            fn=save_audio,
                           inputs=[audio_input],
                           outputs=[status_output, transcribe_button]
        )
        
        transcribe_button.click(
            fn=transcribe,
            inputs=[],
            outputs=[transcription_result, status_output, vector_search_button],
            show_progress=True
        )

        vector_search_button.click(
            fn=vector_search,
            inputs=[transcription_result],
            outputs=[
                result_1,
                result_2,
                result_3,
                processing_time_result,
                link_1,
                link_2,
                link_3
                ],
            show_progress=True
        )

        submit1_button.click(
            fn=submit_rating,
            inputs=[rating1_dropdown, result_1],
            outputs=[],
        )
        submit2_button.click(
            fn=submit_rating,
            inputs=[rating2_dropdown, result_2],
            outputs=[],
        )
        submit3_button.click(
            fn=submit_rating,
            inputs=[rating3_dropdown, result_3],
            outputs=[],
        )

    return demo

if __name__ == "__main__":
    print("Loading Speech-to-Text model: Whisper ...")
    global stt_model
    stt_model = load_stt()
    print("Whisper loaded.")

    print("Loading Sentence Transformer: Distiluse ...")
    global emb_model
    emb_model = load_emb()
    print("Distiluse loaded.")

    print("App starting!")
    demo = create_ui()
    demo.launch(debug=True, share=True)
