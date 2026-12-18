"""Polling handler for the existing @SpeechSenceBot registration."""
import asyncio
from collections import deque
from io import BytesIO
import os
import math
import logging
import time
from contextlib import asynccontextmanager

LABELS = {'neutral':'Нейтральная','positive':'Позитивная','negative':'Негативная'}
MAX_AUDIO = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 600
ERRORS = {'ood':'Сообщение вне целевого домена: не могу достоверно определить тональность.','invalid_input':'Некорректный или слишком большой файл/текст.','asr_error':'Не удалось распознать речь.','model_error':'Ошибка модели. Попробуйте позже.','service_unavailable':'Сервис анализа пока недоступен.'}


MAX_PENDING = 4
AUDIO_REQUEST_TIMEOUT = 300
QUEUE_WAIT_TIMEOUT = 180
logger = logging.getLogger(__name__)


class QueueFull(RuntimeError):
    pass


class QueueWaitTimeout(RuntimeError):
    pass


def audio_request_timeout(duration):
    return min(AUDIO_REQUEST_TIMEOUT, max(60, 30 + 1.5 * duration))


async def finish_progress(message, progress, text):
    if progress is not None:
        try:
            await progress.edit_text(text)
            return
        except Exception as exc:
            logger.warning('BOT_PROGRESS_EDIT_FAILURE category=%s', type(exc).__name__)
    await message.reply(text)
    if progress is not None:
        try:
            await progress.delete()
        except Exception as exc:
            logger.warning('BOT_PROGRESS_DELETE_FAILURE category=%s', type(exc).__name__)


class RequestQueue:
    """One inference at a time; bound admitted work, including waiters."""
    def __init__(self, capacity=MAX_PENDING):
        self.capacity = capacity
        self._tickets = deque()

    @property
    def pending(self):
        return len(self._tickets)

    @asynccontextmanager
    async def slot(self, notify=None):
        if self.pending >= self.capacity:
            raise QueueFull()
        waiting = self.pending > 0
        ticket = asyncio.get_running_loop().create_future()
        self._tickets.append(ticket)
        if not waiting:
            ticket.set_result(None)
        try:
            if notify is not None:
                await notify(waiting)
            try:
                await asyncio.wait_for(asyncio.shield(ticket), timeout=QUEUE_WAIT_TIMEOUT)
            except asyncio.TimeoutError:
                raise QueueWaitTimeout() from None
            yield
        finally:
            was_first = self._tickets[0] is ticket
            self._tickets.remove(ticket)
            if was_first and self._tickets:
                following = self._tickets[0]
                if not following.done():
                    following.set_result(None)


class AudioTooLarge(ValueError):
    pass


class LimitedAudioBuffer(BytesIO):
    def write(self, data):
        if self.tell()+len(data)>MAX_AUDIO:
            raise AudioTooLarge('Audio exceeds limit')
        return super().write(data)


def display_text(value):
    text=str(value or '')
    encoded=text.encode('utf-16-le',errors='replace')
    if len(encoded)>6000:
        return encoded[:6000].decode('utf-16-le',errors='ignore')+'… [сокращено]'
    return text


def render_result(result):
    if not isinstance(result,dict):
        return ERRORS['model_error']
    status=result.get('status')
    if not isinstance(status,str):
        return ERRORS['model_error']
    if status=='ood' and result.get('text'):
        return 'Текст: '+display_text(result['text'])+'\n\n'+ERRORS['ood']
    if status=='service_unavailable' and isinstance(result.get('text'),str) and result['text'].strip():
        return 'Распознанный текст: '+display_text(result['text'])+'\n\nТональность временно недоступна. Режим только расшифровки (предварительная модель ASR).'
    if status!='ok':
        return ERRORS.get(status,ERRORS['service_unavailable'])
    sentiment=result.get('sentiment')
    probabilities=result.get('probabilities')
    if not isinstance(sentiment,str) or sentiment not in LABELS or not isinstance(probabilities,dict) or set(probabilities)!=set(LABELS):
        return ERRORS['model_error']
    try:
        p={k:float(v) for k,v in probabilities.items()}
        if any(not math.isfinite(v) or not 0<=v<=1 for v in p.values()) or not math.isclose(sum(p.values()),1,rel_tol=0,abs_tol=1e-5):
            raise ValueError('bad probabilities')
        if result.get('sentiment_id')!=list(LABELS).index(sentiment) or not math.isclose(float(result['confidence']),p[sentiment],abs_tol=1e-5):
            raise ValueError('inconsistent decision')
    except (ValueError,TypeError,KeyError):
        return ERRORS['model_error']
    text=display_text(result.get('text'))
    return 'Результат анализа\n\nТекст: '+text+'\nТональность: '+LABELS[sentiment]+'\nУверенность: '+f'{p[sentiment]:.1%}'+'\n\n'+'\n'.join(f'{LABELS[k]}: {p[k]:.1%}' for k in LABELS)


def demo_allowlist(mode, raw_ids):
    """Enable a private demo only via explicit, valid deployment config."""
    if mode == '0':
        return None
    if mode != '1':
        raise ValueError('SPEECHSENSE_TELEGRAM_DEMO_MODE must be 0 or 1')
    values = [value.strip() for value in raw_ids.split(',')]
    if len(values) > 100 or any(
        not value.isascii() or not value.isdecimal() or not 1 <= len(value) <= 16
        or not 0 < int(value) < 2**52
        for value in values
    ):
        raise ValueError('Private demo requires 1–100 valid Telegram user IDs')
    return frozenset(map(int, values))


def demo_allows_message(message, allowlist):
    if allowlist is None:
        return True
    sender = getattr(message, 'from_user', None)
    chat = getattr(message, 'chat', None)
    return (
        sender is not None
        and not getattr(sender, 'is_bot', True)
        and type(sender.id) is int
        and sender.id in allowlist
        and getattr(chat, 'type', None) == 'private'
        and getattr(chat, 'id', None) == sender.id
    )


async def main():
    from aiogram import Bot, Dispatcher, F
    from aiogram.filters import CommandStart
    import aiohttp
    allowlist=demo_allowlist(os.environ.get('SPEECHSENSE_TELEGRAM_DEMO_MODE', '0'),
                             os.environ.get('SPEECHSENSE_TELEGRAM_DEMO_USER_IDS', ''))
    token=os.environ['BOT_TOKEN']
    base=os.environ['SPEECHSENSE_SERVER_URL'].rstrip('/')
    if not base.startswith(('http://','https://')):
        raise ValueError('Invalid server URL')
    bot=Bot(token=token)
    dp=Dispatcher()
    if allowlist is not None:
        # Root observer filter applies before /start, voice/audio, text or future handlers.
        async def allow_private_demo(message):
            return demo_allows_message(message, allowlist)
        dp.message.filter(allow_private_demo)
    seen=set()
    order=deque()
    queue=RequestQueue()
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
            await message.answer('Пришлите голосовое сообщение для расшифровки или текст для анализа тональности. Длинные записи могут обрабатываться несколько минут.')
        async def request_result(endpoint, timeout=120, **kwargs):
            started=time.monotonic()
            try:
                async with session.post(base+endpoint,timeout=aiohttp.ClientTimeout(total=timeout,connect=15),**kwargs) as response:
                    result=await response.json()
                    if not isinstance(result,dict):
                        raise ValueError('Invalid server response')
                logger.info('BOT_API_RESULT route=%s status=%s seconds=%.3f',endpoint,
                    result.get('status') if result.get('status') in ERRORS or result.get('status')=='ok' else 'unknown',
                    time.monotonic()-started)
                return render_result(result)
            except asyncio.TimeoutError:
                logger.warning("BOT_API_TIMEOUT route=%s",endpoint)
                return 'Время обработки истекло. Попробуйте отправить более короткую запись.'
            except (aiohttp.ClientError,ValueError) as exc:
                logger.warning("BOT_API_FAILURE route=%s category=%s",endpoint,type(exc).__name__)
                return ERRORS['service_unavailable']
        async def handle(message, item=None):
            progress=None
            processing='⏳ Обрабатываю сообщение…'
            async def notify(waiting):
                nonlocal progress
                progress=await message.reply('⏳ Сообщение в очереди…' if waiting else processing)
            try:
                async with queue.slot(notify):
                    if progress.text != processing:
                        await progress.edit_text(processing)
                    if item is not None:
                        with LimitedAudioBuffer() as data:
                            await bot.download(item,destination=data)
                            form=aiohttp.FormData()
                            form.add_field('file',data.getvalue(),filename='input.audio',content_type='application/octet-stream')
                            reply=await request_result('/v1/predict/audio',timeout=audio_request_timeout(item.duration),data=form)
                    else:
                        reply=await request_result('/v1/predict/text',json={'text':message.text})
            except QueueFull:
                reply='Очередь заполнена. Повторите отправку после завершения предыдущих сообщений.'
            except QueueWaitTimeout:
                reply='Очередь занята слишком долго. Попробуйте ещё раз позже.'
            except AudioTooLarge:
                reply=ERRORS['invalid_input']
            except Exception as exc:
                logger.warning('BOT_PROCESSING_FAILURE category=%s',type(exc).__name__)
                reply=ERRORS['service_unavailable']
            await finish_progress(message,progress,reply)
        @dp.message(F.voice | F.audio)
        async def audio(message):
            if not remember(message):
                return
            item=message.voice or message.audio
            if (item.file_size is not None and item.file_size>MAX_AUDIO) or item.duration>MAX_AUDIO_SECONDS:
                await message.reply(ERRORS['invalid_input'])
                return
            await handle(message,item)
        @dp.message(F.text)
        async def text(message):
            if remember(message):
                await handle(message)
        try:
            await dp.start_polling(bot)
        finally:
            await bot.session.close()


if __name__=='__main__':
    asyncio.run(main())
