import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def send_email(recipient, subject, body, sender, password, cc=None, attachments=None):
    msg = MIMEMultipart()
    msg['From'] = sender
    msg['To'] = recipient
    msg['Subject'] = subject
    if cc:
        msg['Cc'] = ', '.join(cc)

    msg.attach(MIMEText(body, 'plain'))

    # Kirim email
    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender, password)
            server.sendmail(sender, [recipient] + (cc if cc else []), msg.as_string())
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False
