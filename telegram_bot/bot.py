"""Polling handler for the existing @SpeechSenceBot registration."""
import asyncio
from collections import deque
from io import BytesIO
import os
import math

LABELS = {'neutral':'Нейтральная','positive':'Позитивная','negative':'Негативная'}
MAX_AUDIO = 20 * 1024 * 1024
ERRORS = {'ood':'Сообщение вне целевого домена: не могу достоверно определить тональность.','invalid_input':'Некорректный или слишком большой файл/текст.','asr_error':'Не удалось распознать речь.','model_error':'Ошибка модели. Попробуйте позже.','service_unavailable':'Сервис анализа пока недоступен.'}


def render_result(result):
    status=result.get('status')
    if status!='ok':
        return ERRORS.get(status,'Сервис анализа пока недоступен.')
    sentiment=result.get('sentiment')
    probabilities=result.get('probabilities')
    if sentiment not in LABELS or not isinstance(probabilities,dict) or set(probabilities)!=set(LABELS):
        return ERRORS['model_error']
    try:
        p={k:float(v) for k,v in probabilities.items()}
        if any(not math.isfinite(v) or not 0<=v<=1 for v in p.values()) or not math.isclose(sum(p.values()),1,rel_tol=0,abs_tol=1e-5):
            raise ValueError('bad probabilities')
        if result.get('sentiment_id')!=list(LABELS).index(sentiment) or not math.isclose(float(result['confidence']),p[sentiment],abs_tol=1e-5):
            raise ValueError('inconsistent decision')
    except (ValueError,TypeError,KeyError):
        return ERRORS['model_error']
    text=str(result.get('text') or '')
    if len(text)>3000:
        text=text[:3000]+'… [сокращено]'
    return 'Результат анализа\n\nТекст: '+text+'\nТональность: '+LABELS[sentiment]+'\nУверенность: '+f'{p[sentiment]:.1%}'+'\n\n'+'\n'.join(f'{LABELS[k]}: {p[k]:.1%}' for k in LABELS)


async def main():
    from aiogram import Bot, Dispatcher, F
    from aiogram.filters import CommandStart
    import aiohttp
    token=os.environ['BOT_TOKEN']
    base=os.environ['SPEECHSENSE_SERVER_URL'].rstrip('/')
    if not base.startswith(('http://','https://')):
        raise ValueError('Invalid server URL')
    bot=Bot(token=token)
    dp=Dispatcher()
    seen=set()
    order=deque()
    limit=asyncio.Semaphore(4)
    def remember(message):
        key=(message.chat.id,message.message_id)
        if key in seen:
            return False
        seen.add(key)
        order.append(key)
        if len(order)>10000:
            seen.discard(order.popleft())
        return True
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        @dp.message(CommandStart())
        async def start(message):
            await message.answer('Пришлите текст или голосовое сообщение для анализа тональности.')
        async def send(message, endpoint, **kwargs):
            async with limit:
                try:
                    async with session.post(base+endpoint,**kwargs) as response:
                        result=await response.json()
                        if not isinstance(result,dict):
                            raise ValueError('Invalid server response')
                    await message.answer(render_result(result))
                except (aiohttp.ClientError,asyncio.TimeoutError,ValueError):
                    await message.answer(ERRORS['service_unavailable'])
        @dp.message(F.voice | F.audio)
        async def audio(message):
            if not remember(message):
                return
            item=message.voice or message.audio
            if item.file_size is not None and item.file_size>MAX_AUDIO:
                await message.answer(ERRORS['invalid_input'])
                return
            try:
                with BytesIO() as data:
                    await bot.download(item,destination=data)
                    if data.getbuffer().nbytes>MAX_AUDIO:
                        await message.answer(ERRORS['invalid_input'])
                        return
                    form=aiohttp.FormData()
                    form.add_field('file',data.getvalue(),filename='input.audio',content_type='application/octet-stream')
                    await send(message,'/v1/predict/audio',data=form)
            except Exception:
                await message.answer(ERRORS['service_unavailable'])
        @dp.message(F.text)
        async def text(message):
            if remember(message):
                await send(message,'/v1/predict/text',json={'text':message.text})
        try:
            await dp.start_polling(bot)
        finally:
            await bot.session.close()


if __name__=='__main__':
    asyncio.run(main())
