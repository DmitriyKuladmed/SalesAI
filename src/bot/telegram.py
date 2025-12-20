"""Telegram bot for sales assistant agent."""

import os
import logging
from typing import Dict
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from dotenv import load_dotenv

from src.agent import create_agent

load_dotenv()

# Enable logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


class TelegramBot:
    """Telegram bot wrapper for sales assistant agent."""
    
    def __init__(self, token: str = None):
        """
        Initialize Telegram bot.
        
        Args:
            token: Telegram bot token (or from TELEGRAM_BOT_TOKEN env var)
        """
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN")
        if not self.token:
            raise ValueError("TELEGRAM_BOT_TOKEN must be set in environment or passed as argument")
        
        # Create agent
        logger.info("Initializing sales assistant agent...")
        self.agent = create_agent()
        logger.info("Agent initialized successfully")
        
        # Create application
        self.application = Application.builder().token(self.token).build()
        
        # Register handlers
        self._register_handlers()
    
    def _register_handlers(self):
        """Register command and message handlers."""
        # Start command
        self.application.add_handler(CommandHandler("start", self._start_command))
        self.application.add_handler(CommandHandler("help", self._help_command))
        
        # Message handler (text messages)
        self.application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message)
        )
    
    async def _start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        welcome_message = (
            "👋 Привет! Я ассистент по продажам.\n\n"
            "Я могу помочь вам узнать о доступных услугах и их стоимости.\n\n"
            "Просто задайте мне вопрос, например:\n"
            "• Какие услуги по диагностике доступны?\n"
            "• Сколько стоит диагностика выхлопной системы?\n"
            "• Подскажите услуги по ремонту подвески.\n\n"
            "Используйте /help для получения справки."
        )
        await update.message.reply_text(welcome_message)
    
    async def _help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        help_message = (
            "📖 Справка по использованию бота\n\n"
            "Я могу ответить на вопросы о:\n"
            "• Доступных услугах\n"
            "• Стоимости услуг\n"
            "• Категориях услуг\n"
            "• Описании услуг\n\n"
            "Примеры запросов:\n"
            "• \"Какие услуги по диагностике доступны?\"\n"
            "• \"Сколько стоит замена масла?\"\n"
            "• \"Подскажите услуги по ремонту подвески\"\n\n"
            "Просто напишите ваш вопрос, и я постараюсь помочь!"
        )
        await update.message.reply_text(help_message)
    
    async def _handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle text messages from users."""
        user_message = update.message.text
        user_id = update.effective_user.id
        
        logger.info(f"Received message from user {user_id}: {user_message}")
        
        # Show typing indicator
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id,
            action="typing"
        )
        
        try:
            # Get response from agent
            # Use user_id as thread_id to maintain conversation context per user
            config = {"configurable": {"thread_id": f"telegram_{user_id}"}}
            response = self.agent.invoke(user_message, config=config)
            
            # Send response
            await update.message.reply_text(response)
            logger.info(f"Sent response to user {user_id}")
            
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            error_message = (
                "Извините, произошла ошибка при обработке вашего запроса. "
                "Пожалуйста, попробуйте еще раз позже."
            )
            await update.message.reply_text(error_message)
    
    def run(self):
        """Start the bot."""
        logger.info("Starting Telegram bot...")
        self.application.run_polling(allowed_updates=Update.ALL_TYPES)


def main():
    """Main function to run Telegram bot."""
    try:
        bot = TelegramBot()
        bot.run()
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()



