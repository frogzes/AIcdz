import asyncio
import logging
import json
import os
import sys
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from aiogram.types import FSInputFile, InlineKeyboardMarkup, InlineKeyboardButton, CallbackQuery
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from openai import AsyncOpenAI

# Загружаем ключи
load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL_NAME = "arcee-ai/trinity-large-preview:free"
MAX_CONCURRENT_REQUESTS = 5

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

ai_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

# Инициализация бота
bot = Bot(token=BOT_TOKEN)
storage = MemoryStorage()
dp = Dispatcher(storage=storage)


# Состояния
class GenStates(StatesGroup):
    waiting_for_mode = State()


JSON_EXAMPLE = """[
  {
    "question": "Столица Франции?",
    "options": ["Лондон", "Париж", "Берлин", "Рим"],
    "correct_option_index": 1
  }
]"""


async def process_question_ai(question_data, mode, semaphore):
    # Используем семафор для ограничения количества запросов
    async with semaphore:
        original_q = question_data.get('question', '')
        original_opts = question_data.get('options', [])
        correct_idx = question_data.get('correct_option_index', 0)

        if not original_q:
            return None

        # Получаем текст правильного ответа
        if 0 <= correct_idx < len(original_opts):
            correct_val = original_opts[correct_idx]
        else:
            correct_val = "Unknown"

        # Формируем промпт
        opts_json = json.dumps(original_opts, ensure_ascii=False)

        # Инструкция для JSON формата (вынесена в переменную для чистоты)
        json_instruction = 'Верни ТОЛЬКО JSON: {"new_question": "...", "new_options": [...], "new_correct_index": int}'

        if mode == 'rewrite':
            system_role = "Ты редактор тестов. Перепиши вопрос и ответы другими словами, сохранив смысл."
            user_content = f"Вопрос: {original_q}\nВарианты: {opts_json}\nПравильный ответ: {correct_val}"
        else:
            system_role = "Ты учитель. Придумай новый аналогичный вопрос на ту же тему. Можешь полностью менять задания и вопросы, но ответ оставляй преждним"
            user_content = f"Тема вопроса: {original_q}\nПравильный ответ: {correct_val}"

        try:
            response = await ai_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_role + " " + json_instruction},
                    {"role": "user", "content": user_content}
                ],
                temperature=0.8,
                response_format={"type": "json_object"}
            )

            content = response.choices[0].message.content.strip()

            # Удаляем Markdown если он есть
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()

            res_json = json.loads(content)

            return {
                "question": res_json.get('new_question'),
                "options": res_json.get('new_options'),
                "correct_option_index": res_json.get('new_correct_index')
            }
        except Exception as e:
            logging.error(f"AI Error: {e}")
            return question_data


@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    await message.answer(
        "Я ИИ генератор тестов.</b>\n\n"
        "Отправь мне <code>.json</code> файл или текст в формате JSON.\n\n"
        "<b>Пример:</b>",
        parse_mode="HTML"
    )
    await message.answer(f"<code>{JSON_EXAMPLE}</code>", parse_mode="HTML")


# Вспомогательная функция
async def prepare_questions(message: types.Message, state: FSMContext, questions: list):
    if not isinstance(questions, list) or len(questions) == 0:
        await message.reply("❌ Ошибка: JSON должен быть списком вопросов [...].")
        return

    await state.update_data(questions=questions)

    keyboard = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Перефразировать", callback_data="mode_rewrite")],
        [InlineKeyboardButton(text="Новые вопросы", callback_data="mode_new")]
    ])

    await message.reply(f"Загружено вопросов: {len(questions)}. Выберите режим:", reply_markup=keyboard)
    await state.set_state(GenStates.waiting_for_mode)


# Обработка текстового JSON
@dp.message(F.text)
async def handle_text_json(message: types.Message, state: FSMContext):
    if message.text.startswith('/'):
        return

    try:
        data = json.loads(message.text)
        await prepare_questions(message, state, data)
    except json.JSONDecodeError:
        await message.reply("Неверный формат JSON. Проверьте скобки и запятые.")


# Обработка файла
@dp.message(F.document)
async def handle_document(message: types.Message, state: FSMContext):
    if not message.document.file_name.endswith('.json'):
        await message.reply("Нужен файл .json")
        return

    file_info = await bot.get_file(message.document.file_id)
    file_io = await bot.download_file(file_info.file_path)

    try:
        # Читаем и декодируем байты в строку
        text_content = file_io.read().decode('utf-8')
        data = json.loads(text_content)
        await prepare_questions(message, state, data)
    except Exception as e:
        logging.error(f"File Error: {e}")
        await message.reply("Ошибка чтения файла.")


@dp.callback_query(GenStates.waiting_for_mode)
async def process_callback_mode(callback: CallbackQuery, state: FSMContext):
    await callback.answer()

    # Проверяем, есть ли данные data
    if not callback.data or '_' not in callback.data:
        return

    mode = callback.data.split('_')[1]

    user_data = await state.get_data()
    questions = user_data.get('questions', [])

    status_msg = await callback.message.edit_text("В работе...", parse_mode="HTML")
    await bot.send_chat_action(callback.message.chat.id, "typing")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    # Создаем список задач
    tasks = []
    for q in questions:
        tasks.append(process_question_ai(q, mode, semaphore))

    # Запускаем все задачи
    results = await asyncio.gather(*tasks)

    out_filename = f"result_{callback.from_user.id}.json"
    with open(out_filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    output_file = FSInputFile(out_filename)
    await callback.message.answer_document(
        output_file,
        caption=f"Готово, обработано вопросов: {len(results)}"
    )

    if os.path.exists(out_filename):
        os.remove(out_filename)

    await status_msg.delete()
    await state.clear()


async def main():
    print("Бот запущен")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Бот остановлен")