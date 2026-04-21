import requests
from requests.auth import HTTPBasicAuth
import json
from datetime import datetime

# Zoom Server-to-Server OAuth credentials
client_id = "yKCriLcSRgWcNYaWF2sAWg"
client_secret = "bPgTOn78WL74zMZi6bbzUNUisG9Nwivv"
account_id = "0kkb2O5YQAmoFeuNLatOsQ"
zoom_user_email = "osctest03@gmail.com"

def get_zoom_token():
    response = requests.post(
        "https://zoom.us/oauth/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "account_credentials",
            "account_id": account_id
        },
        auth=HTTPBasicAuth(client_id, client_secret),
    )
    if response.status_code == 200:
        return response.json()["access_token"]
    else:
        raise Exception(f"Failed to get Zoom token: {response.text}")

def create_zoom_meeting(token, topic, date, time, duration):
    meeting_datetime = f"{date}T{time}:00"
    start_time = datetime.fromisoformat(meeting_datetime)

    meeting_data = {
        "topic": topic,
        "type": 2,
        "start_time": start_time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration": duration,
        "timezone": "Asia/Jakarta",
        "settings": {
            "host_video": True,
            "participant_video": True,
            "join_before_host": False,
            "mute_upon_entry": True,
            "auto_recording": "none"
        }
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        f"https://api.zoom.us/v2/users/{zoom_user_email}/meetings",
        headers=headers,
        data=json.dumps(meeting_data)
    )

    if response.status_code == 201:
        return response.json()
    else:
        raise Exception(f"Failed to create Zoom meeting: {response.text}")
