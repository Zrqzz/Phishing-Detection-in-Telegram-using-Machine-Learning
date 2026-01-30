import threading

from bot.bot_handler import run_bot  # Make sure to import the Telegram bot function correctly
from backend.app import app  # Make sure to import the Flask app correctly


# Function to run Flask in a separate thread
def run_flask():
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)  # <--- Disable reloader to fix the threading issue


# Function to run the Telegram bot
def run_telegram_bot():
    run_bot()  # Ensure the correct function to start the Telegram bot is in bot_handler.py


if __name__ == "__main__":
    # Run Flask in a separate thread
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.start()  # Start Flask in background thread

    # Run the Telegram bot in the main thread
    run_telegram_bot()  # This keeps the bot running in the main thread

