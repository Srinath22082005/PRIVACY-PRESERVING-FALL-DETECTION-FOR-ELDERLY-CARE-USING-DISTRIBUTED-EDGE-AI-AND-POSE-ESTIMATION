import time
import os
import sys
import threading
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALARM_SOUND_PATH, ESCALATION_TIME, CALL_DELAY

"""
Twilio setup: 
1. pip install twilio
2. https://twilio.com → Account SID, Auth Token, Phone #
3. Update below
"""
TWILIO_ENABLED = os.getenv("TWILIO_ENABLED", "1").strip().lower() in ("1", "true", "yes", "y")
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_SID", "ACXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_TOKEN", "your_auth_token_here")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE", "+12025550123")  # Dummy Twilio phone number

CARETAKER_NUMBERS = [
    n.strip() for n in [
        os.getenv("TWILIO_CARETAKER1", "+10000000000"),  # Dummy caretaker number 1
        os.getenv("TWILIO_CARETAKER2", "+10000000001"),
        os.getenv("TWILIO_CARETAKER3", "+10000000002")
    ] if n and n.strip()
]

DEFAULT_SMS_RETRY = 2


class AlertManager:
    def __init__(self):
        self.twilio_client = None
        if TWILIO_ENABLED:
            try:
                from twilio.rest import Client
                self.twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                print("✅ Twilio enabled")
            except Exception:
                print("⚠️ Twilio import failed - SMS alerts may not work")
        else:
            print("ℹ️ Twilio disabled - SMS alerts not active")
        self.reset()

    def play_sound(self):
        # Sound alerts are disabled for now. Uncomment this method to restore audio alarms.
        print("🔇 Sound alert is disabled.")

    def _send_message(self, body, number, retries=DEFAULT_SMS_RETRY):
        if not TWILIO_ENABLED:
            print(f"📢 Alert (Twilio disabled): {body}")
            return True

        if self.twilio_client is None:
            print("❌ Alert failed: Twilio client not initialized.")
            return False

        for attempt in range(1, retries + 1):
            try:
                # Set a timeout of 5 seconds for SMS sending
                self.twilio_client.messages.create(
                    body=body,
                    from_=TWILIO_PHONE_NUMBER,
                    to=number
                )
                print(f"✅ SMS sent to {number} (attempt {attempt})")
                return True
            except Exception as e:
                print(f"❌ SMS failed to {number} on attempt {attempt}: {e}")
                time.sleep(0.2)  # Reduced sleep time
        return False

    def send_sms(self, message_body=None):
        if message_body is None:
            message_body = "🚨 EMERGENCY ALERT: Fall detected. Person needs immediate assistance."

        success = True
        if not CARETAKER_NUMBERS:
            print("❌ No caretaker numbers configured to send SMS.")
            return False

        for number in CARETAKER_NUMBERS:
            if not self._send_message(message_body, number):
                success = False

        self.sms_sent = success
        return success

    def send_alert_fall(self):
        """Send alert when person falls"""
        return self.send_sms("⚠️ ALERT: Person has fallen. Please check immediately.")

    def send_alert_recovery(self):
        """Send alert when person recovers/becomes normal"""
        return self.send_sms("✅ UPDATE: Person has recovered and is now normal. All is well.")

    def make_call(self):
        # Call alerts disabled. SMS only.
        pass

    def trigger_sound(self):
        # Sound alerts are disabled. Audio alarms commented out.
        pass

    def escalate(self):
        # SMS escalation handled in 4-state system
        pass

    def reset(self):
        self.alert_start_time = None
        self.sms_sent = False
        self.call_made = False
        self.sound_played = False
        print("🔄 Alert system reset")

