import os
import gradio as gr
import array
import numpy as np
import oracledb
import yaml
import re
import time
import httpx
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import engine.email_engine as email_engine
import engine.zoom_engine as zoom_engine
from datetime import datetime
import pytz
import gradio.themes as grthemes

# === Load Config ===
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

USERNAME = config["username"]
PASSWORD = config["password"]
DSN = config["connection_string"]
WALLET = config["wallet_location"]
TABLE_NAME = config["table_name"]
EMBEDDING_MODEL = config["embedding_model"]
EMAIL_SUPPORT = config.get("email_support", "osctest03@gmail.com")
SENDER_EMAIL = config.get("app_sender_email", "osctest03@gmail.com")
SENDER_PASS = config.get("app_sender_password")
AG_ENDPOINT = config["ag_endpoint"]
AG_MODEL_NAME = config["ag_model_name"]

emb_model = SentenceTransformer(EMBEDDING_MODEL)

# === Embedding & Vector Search ===
def extract_embedding(text: str):
    return emb_model.encode(text).tolist()

def vector_search_full_output(query: str) -> List[Dict]:
    with oracledb.connect(user=USERNAME, password=PASSWORD, dsn=DSN,
                          config_dir=WALLET, wallet_location=WALLET, wallet_password=PASSWORD) as conn:
        with conn.cursor() as cursor:
            emb = array.array("f", extract_embedding(query))
            cursor.execute(f"""
                SELECT complaint_id, complaint_recommendation, action_3, url
                FROM {TABLE_NAME}
                ORDER BY VECTOR_DISTANCE(complaint_embedding, :1, EUCLIDEAN)
                FETCH FIRST 3 ROWS ONLY
            """, [emb])
            rows = cursor.fetchall()
            cols = [col[0] for col in cursor.description]
            results = [dict(zip(cols, row)) for row in rows]
            for r in results:
                r["complaint_type"] = r.pop("ACTION_3")
            return results

def format_vector_results_html(results: List[Dict]) -> str:
    html = "<div style='font-family: sans-serif; padding: 12px;'>"
    for i, r in enumerate(results, 1):
        html += f"""
        <div style='margin-bottom: 20px;
                    border-left: 5px solid #D81B60;
                    padding: 16px 20px;
                    background-color: var(--body-background);
                    color: var(--body-text-color);
                    box-shadow: 0 2px 6px rgba(0,0,0,0.1);
                    border-radius: 8px;'>
            <div style='font-size: 18px; font-weight: bold; margin-bottom: 10px; color: #D81B60;'>Rekomendasi #{i}</div>
            <div><b>Jenis Keluhan:</b> {r.get("complaint_type", "-")}</div>
            <div><b>Solusi:</b> {r.get("COMPLAINT_RECOMMENDATION", "-")}</div>
        """
        if r.get("URL"):
            html += f"<div><b>Info lebih lanjut:</b> <a href='{r['URL']}' target='_blank' style='color:#1E88E5;'>Klik di sini</a></div>"
        html += "</div>"
    html += "<div style='margin-top: 16px; font-weight: 600; font-size: 16px;'>Apakah jawaban ini membantu?</div></div>"
    return html

# === Email Sender with Optional Zoom Info ===
def send_email_to_support(email: str, complaint: str, search_results: List[Dict]) -> bool:
    subject = f"Keluhan Pelanggan: {email}"
    if not email or not search_results:
        return False

    try:
        body = f"""Detail Keluhan Pelanggan:
            ========================
            Email: {email}
            Keluhan: {complaint}

            Hasil Rekomendasi:
            ======================\n"""

        token = zoom_engine.get_zoom_token()
        zoom_link = None

        for i, r in enumerate(search_results, 1):
            complaint_type = r.get("complaint_type", "").strip().lower()
            body += f"""
                - Rekomendasi #{i}
                - Complaint ID: {r.get('COMPLAINT_ID', '-')}
                - Complaint Type: {r.get('complaint_type', '-')}
                - Recommendation: {r.get('COMPLAINT_RECOMMENDATION', '-')}
                """
            if r.get("URL"):
                body += f"  - URL: {r['URL']}\n"

            if complaint_type in ["ganti paket", "reaktivasi prabayar", "berhenti berlangganan indihome", "service request"]:
                body += "  - Tindak Lanjut: Perlu tindak lanjut dari tim Teknis\n"

            if "orbit" in complaint_type and not zoom_link:
                meeting = zoom_engine.create_zoom_meeting(
                    token=token,
                    topic="Pengecekan sistem konfigurasi modem dan perangkat",
                    date=datetime.now().strftime("%Y-%m-%d"),
                    time="14:00",
                    duration=30
                )
                zoom_link = meeting.get("join_url")

        # Tambahkan Zoom di bagian akhir email
        if zoom_link:
            body += f"""
                \nUntuk menangani masalah ini, silakan bergabung dengan tim kami melalui Zoom menggunakan detail berikut:

                Topik    : Sesi Klarifikasi Pelanggan
                Waktu    : Hari ini pukul 14:00 WIB
                Durasi   : 30 menit
                Link Zoom: {zoom_link}

                Pastikan Anda sudah menginstal aplikasi Zoom sebelum sesi dimulai.
                """

        email_engine.send_email(
            recipient=email,
            subject=subject,
            body=body,
            sender=SENDER_EMAIL,
            password=SENDER_PASS,
            cc=[EMAIL_SUPPORT]
        )
        return True

    except Exception as e:
        print("Email error:", str(e))
        return False

# === Chat State ===
class ChatState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.user_email = None
        self.complaint = None
        self.results = None
        self.awaiting_feedback = False
        self.greeted = False
        self.first_user_input = None

    def is_valid_email(self, email: str) -> bool:
        pattern = r"^[\w\.-]+@([\w\.-]+\.\w+)$"
        allowed = {"gmail.com", "yahoo.com", "outlook.com", "icloud.com", "hotmail.com"}
        return bool(re.match(pattern, email) and email.split('@')[1] in allowed)

state = ChatState()

def get_greeting(current_time: datetime = None) -> str:
    if current_time is None:
        current_time = datetime.now(pytz.timezone("Asia/Jakarta"))
    else:
        if current_time.tzinfo is None:
            current_time = pytz.timezone("Asia/Jakarta").localize(current_time)
        else:
            current_time = current_time.astimezone(pytz.timezone("Asia/Jakarta"))
    hour = current_time.hour
    if hour < 11:
        return "Selamat pagi"
    elif hour < 15:
        return "Selamat siang"
    elif hour < 19:
        return "Selamat sore"
    else:
        return "Selamat malam"

def extract_greeting_from_user(message: str) -> str:
    message = message.lower()
    if "pagi" in message:
        return "Selamat pagi"
    elif "siang" in message:
        return "Selamat siang"
    elif "sore" in message:
        return "Selamat sore"
    elif "malam" in message:
        return "Selamat malam"
    return get_greeting()

def is_greeting(text: str) -> bool:
    greetings = ["selamat pagi", "selamat siang", "selamat sore", "selamat malam", "halo"]
    return any(g in text.lower() for g in greetings)

def simulate_typing(text: str):
    yield {"role": "assistant", "content": text}

# === Chat Handler ===
async def generate_message(message: str, history: List):
    if not state.greeted:
        state.greeted = True
        state.first_user_input = message
        greeting = extract_greeting_from_user(message)
        text = f"{greeting}, Boleh saya tahu alamat email Anda terlebih dahulu?"
        for chunk in simulate_typing(text):
            yield chunk
        return

    if state.first_user_input and message == state.first_user_input:
        for chunk in simulate_typing("Silakan masukkan alamat email Anda."):
            yield chunk
        return

    if not state.user_email and state.is_valid_email(message):
        state.user_email = message
        for chunk in simulate_typing("Terima kasih. Silakan sampaikan keluhan Anda."):
            yield chunk
        return

    if not state.user_email:
        if is_greeting(message):
            for chunk in simulate_typing("Silakan masukkan alamat email Anda terlebih dahulu."):
                yield chunk
        else:
            for chunk in simulate_typing("Mohon masukkan alamat email yang valid."):
                yield chunk
        return

    if not state.complaint:
        state.complaint = message
        state.results = vector_search_full_output(message)
        if state.results:
            state.awaiting_feedback = True
            html = format_vector_results_html(state.results)
            yield gr.HTML(html)
        else:
            reply = "Maaf, saya tidak menemukan solusi yang tepat. Keluhan Anda akan diteruskan ke tim teknis."
            state.awaiting_feedback = True
            for chunk in simulate_typing(reply + "\nApakah jawaban ini membantu?"):
                yield chunk
        return

    if state.awaiting_feedback:
        state.awaiting_feedback = False
        if any(w in message.lower() for w in ["ya", "sudah", "membantu", "oke", "terima kasih"]):
            state.reset()
            for chunk in simulate_typing("Senang bisa membantu. Terima kasih telah menghubungi layanan agent."):
                yield chunk
        else:
            filtered_result = [r for r in state.results if r.get("complaint_type")] if state.results else []
            sent = send_email_to_support(state.user_email, state.complaint, filtered_result[:3])
            if sent:
                for chunk in simulate_typing(f"Keluhan Anda sudah kami teruskan ke tim teknis. Akan dihubungi via email {state.user_email} dalam 1x24 jam."):
                    yield chunk
            else:
                for chunk in simulate_typing("Gagal mengirim email. Silakan coba lagi nanti."):
                    yield chunk
            state.reset()
        return

# === Launch Gradio Interface ===
custom_theme = grthemes.Base(primary_hue="rose", secondary_hue="blue")

with gr.Blocks(theme=custom_theme) as demo:
    gr.ChatInterface(
        fn=generate_message,
        type="messages",
        title="Oracle's LLM-powered Chatbot",
        show_progress="full"
    )

if __name__ == "__main__":
    demo.launch(debug=True, share=True)
