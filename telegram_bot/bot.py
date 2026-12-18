"""Polling handler for the existing @SpeechSenceBot registration."""
import asyncio
from collections import deque
from io import BytesIO
import os
import math
import re
from urllib.parse import urlsplit
import logging
import time
from contextlib import asynccontextmanager

LABELS = {'neutral':'Нейтральная','positive':'Позитивная','negative':'Негативная'}
MAX_AUDIO = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 600
ERRORS = {'ood':'Сообщение не похоже на отзыв. Тональность не определена.','invalid_input':'Некорректный или слишком большой файл/текст.','asr_error':'Не удалось распознать речь.','model_error':'Ошибка модели. Попробуйте позже.','service_unavailable':'Сервис анализа пока недоступен.'}


MAX_PENDING = 4
AUDIO_REQUEST_TIMEOUT = 300
QUEUE_WAIT_TIMEOUT = 180
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.hasHandlers():
    logger.addHandler(logging.StreamHandler())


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
    warning=''
    if result.get('input_truncated') is True:
        total=result.get('input_token_count')
        analyzed=result.get('analyzed_token_count')
        if type(total) is int and type(analyzed) is int and 0<analyzed<total:
            warning=f'⚠️ Для тональности учтено {analyzed} из {total} токенов. Остальной текст модель не анализировала.\n\n'
        else:
            warning='⚠️ Модель оценила только часть сообщения из-за ограничения длины.\n\n'
    distribution = '\n'.join(f'{face} {LABELS[key]}: {p[key]:.1%}' for key, face in (
        ('negative', '😤'), ('neutral', '😶'), ('positive', '🤩'),
    ))
    return '✅ Результат анализа\n\n'+warning+'Текст: '+text+'\nТональность: '+LABELS[sentiment]+'\n\n'+distribution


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


PROVISIONAL_PROFILE = 'public-provisional-char-c8-tiny2-v1'
PROVISIONAL_BANNER = '🧪 Предварительная версия анализа\n\n'


def result_for_route(result, *, demo, profile):
    text = render_result(result)
    if (not demo and profile == PROVISIONAL_PROFILE
            and result.get('status') in ('ok', 'ood')):
        return PROVISIONAL_BANNER + text
    return text


DEMO_BANNER = 'Демо-режим · не production\n\n'


def private_demo_backend_options(base, key):
    url = urlsplit(base)
    if (url.scheme not in ('http','https') or url.hostname != 'speechsense-demo.railway.internal'
            or url.username is not None or url.password is not None
            or url.path or url.query or url.fragment):
        raise ValueError('Private demo requires the dedicated Railway backend URL')
    if not re.fullmatch(r'[a-f0-9]{64}', key):
        raise ValueError('Private demo backend key is required')
    return {'headers':{'X-SpeechSense-Demo-Key':key}, 'allow_redirects':False}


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
    demo_base=os.environ.get('SPEECHSENSE_DEMO_SERVER_URL','').rstrip('/') if allowlist is not None else ''
    demo_options=private_demo_backend_options(demo_base,os.environ.get('SPEECHSENSE_DEMO_API_KEY','')) if allowlist is not None else {}
    if urlsplit(base).hostname == 'speechsense-demo.railway.internal':
        raise ValueError('Production backend must not be the private demo')
    bot=Bot(token=token)
    dp=Dispatcher()
    seen=set()
    order=deque()
    queue=RequestQueue()
    demo_queue=RequestQueue()
    def is_demo(message):
        return allowlist is not None and demo_allows_message(message, allowlist)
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
            await message.answer((DEMO_BANNER if is_demo(message) else '')+'Пришлите голосовое сообщение для расшифровки или текст для анализа тональности. Длинные записи могут обрабатываться несколько минут.')
        async def request_result(endpoint, timeout=120, *, demo=False, **kwargs):
            started=time.monotonic()
            try:
                # Check marker and readiness before sending any text or audio bytes.
                target, options = (demo_base,demo_options) if demo else (base,{})
                if demo:
                    async with session.get(target+'/ready',timeout=aiohttp.ClientTimeout(total=10),
                                           **options) as readiness:
                        if readiness.status!=200 or readiness.headers.get('X-SpeechSense-Mode')!='private-demo':
                            raise ValueError('Private demo backend unavailable')
                        state=await readiness.json()
                        if not isinstance(state,dict) or state.get('ready') is not True or state.get('asr_only_available') is not False:
                            raise ValueError('Private demo full analysis is not ready')
                async with session.post(target+endpoint,timeout=aiohttp.ClientTimeout(total=timeout,connect=15),**options,**kwargs) as response:
                    if demo and response.headers.get('X-SpeechSense-Mode')!='private-demo':
                        raise ValueError('Private demo backend marker missing')
                    profile=response.headers.get('X-SpeechSense-Mode')
                    result=await response.json()
                    if not isinstance(result,dict):
                        raise ValueError('Invalid server response')
                data_status=result.get('status')
                status=data_status if isinstance(data_status,str) and (data_status in ERRORS or data_status=='ok') else 'model_error'
                logger.info('BOT_API_RESULT route=%s status=%s seconds=%.3f',endpoint,status,time.monotonic()-started)
                return result_for_route(result,demo=demo,profile=profile),status
            except asyncio.TimeoutError:
                logger.warning("BOT_API_TIMEOUT route=%s",endpoint)
                return 'Время обработки истекло. Попробуйте отправить более короткую запись.','timeout'
            except (aiohttp.ClientError,ValueError) as exc:
                logger.warning("BOT_API_FAILURE route=%s category=%s",endpoint,type(exc).__name__)
                return ERRORS['service_unavailable'],'service_unavailable'
        async def handle(message, item=None):
            started=time.monotonic()
            route='text' if item is None else 'audio'
            progress=None
            demo=is_demo(message)
            request_queue=demo_queue if demo else queue
            processing='⏳ Обрабатываю сообщение…'
            async def notify(waiting):
                nonlocal progress
                progress=await message.reply('⏳ Сообщение в очереди…' if waiting else processing)
            try:
                async with request_queue.slot(notify):
                    if progress.text != processing:
                        await progress.edit_text(processing)
                    if item is not None:
                        with LimitedAudioBuffer() as data:
                            await bot.download(item,destination=data)
                            form=aiohttp.FormData()
                            form.add_field('file',data.getvalue(),filename='input.audio',content_type='application/octet-stream')
                            reply,status=await request_result('/v1/predict/audio',timeout=audio_request_timeout(item.duration),demo=demo,data=form)
                    else:
                        reply,status=await request_result('/v1/predict/text',demo=demo,json={'text':message.text})
            except QueueFull:
                status='queue_full'
                reply='Очередь заполнена. Повторите отправку после завершения предыдущих сообщений.'
            except QueueWaitTimeout:
                status='queue_timeout'
                reply='Очередь занята слишком долго. Попробуйте ещё раз позже.'
            except AudioTooLarge:
                status='invalid_input'
                reply=ERRORS['invalid_input']
            except Exception as exc:
                logger.warning('BOT_PROCESSING_FAILURE category=%s',type(exc).__name__)
                status='service_unavailable'
                reply=ERRORS['service_unavailable']
            try:
                await finish_progress(message,progress,(DEMO_BANNER if demo else '')+reply)
            except Exception:
                status='delivery_error'
                raise
            finally:
                logger.info('BOT_E2E_RESULT route=%s demo=%s status=%s seconds=%.3f',
                            route,int(demo),status,time.monotonic()-started)
        @dp.message(F.voice | F.audio)
        async def audio(message):
            if not remember(message):
                return
            item=message.voice or message.audio
            if (item.file_size is not None and item.file_size>MAX_AUDIO) or item.duration>MAX_AUDIO_SECONDS:
                started=time.monotonic()
                await message.reply(ERRORS['invalid_input'])
                logger.info('BOT_E2E_RESULT route=audio demo=%s status=invalid_input seconds=%.3f',
                            int(is_demo(message)),time.monotonic()-started)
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
