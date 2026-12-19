"""Deterministic authored review-domain contrasts; no production/customer records."""
import itertools
from dataclasses import dataclass

@dataclass(frozen=True)
class Case:
    text: str
    label: int  # 0 review, 1 outside scope
    family: str
    source: str = 'synthetic_author_v1'

# Holdout fixtures are hand-authored and deliberately exclude these full templates.
OBJECTS = (
    "сковорода,чехол,кружка,сумка,шапка,коврик,телефон,наушники,зонт,куртка,"
    "пылесос,зарядка,кабель,стол,стул,лампа,полка,ковёр,рюкзак,кошелёк,"
    "платье,пальто,жилетка,майка,панама,плед,штора,планшет,колонка,клавиатура"
).split(",")
REVIEW = (
    "{x} как в описании", "{x} оказалась удобной", "{x} из заказа, всё норм",
    "{x} в целом неплохая", "{x} прослужила неделю", "{x} с царапинами",
    "{x} в хорошей упаковке", "{x} пришла с браком", "{x} в комплекте",
    "{x} тяжеловата", "{x} неудобно использовать", "{x} работает без нареканий",
    "{x} по размеру подошла", "{x} выглядит хорошо", "{x} с дефектом",
    "{x} по цвету отличается", "{x} в коробке", "{x} пришла вовремя",
)
# Inflection-safe natural Russian replacements. Templates with feminine agreement use only feminine nouns.
FEMININE = {"сковорода", "кружка", "сумка", "шапка", "куртка", "зарядка", "лампа", "полка", "майка", "жилетка", "панама", "штора", "колонка", "клавиатура"}
FEMININE_RULES = {"оказалась", "неплохая", "прослужила", "пришла", "тяжеловата", "подошла"}
SERVICE = {
    "restaurant": ("официант", "администратор", "бариста", "кассир"),
    "delivery": ("курьер", "сотрудник выдачи", "служба доставки", "водитель"),
    "support": ("оператор", "консультант", "сотрудник поддержки", "менеджер"),
}
SERVICE_OBS = (
    "{x} не смог решить вопрос", "{x} ответил через час", "{x} помог с возвратом",
    "{x} всё объяснил", "{x} долго разбирался", "{x} уточнил номер заказа",
    "{x} пришёл вовремя", "{x} был вежлив", "{x} не предупредил о задержке",
)
SCHEDULE = ("встреча", "планёрка", "консультация", "презентация", "репетиция", "экскурсия", "лекция", "видеоконференция", "проверка")
TIME = ("в три часа", "на следующей неделе", "в 15:00", "после обеда", "завтра", "в полдень", "в четверг", "утром", "вечером", "после занятий", "через час", "сегодня")
HOUR = ("к десяти", "к двенадцати", "перед обедом", "после уроков", "во вторник", "пятого числа", "после девяти")
CHORE = ("гладить рубашку", "поставить чайник", "накормить собаку", "достать зонт", "помыть посуду", "закрыть входную дверь", "вынести мусор", "переставить стул", "найти ключи", "снять полотенце", "отнести вещи", "принести коврик")
TOPIC = ("площадь треугольника", "историю фотографии", "теорему Пифагора", "формулу воды", "строение клетки", "положение Луны", "правила шахмат", "движение Земли", "символику герба", "основы геометрии", "расстояние до Марса", "значение слова")
AMBIGUOUS = ("ясно", "спасибо", "неплохо", "класс", "ужасно", "не очень", "нормально", "отлично", "пойдет", "хорошо", "не знаю", "да ладно", "плохо", "всё супер")

def authored():
    out = []
    def add(text, label, family):
        out.append(Case(text, label, family))
    for obj, form in itertools.product(OBJECTS, REVIEW):
        if any(word in form for word in FEMININE_RULES) and obj not in FEMININE:
            continue
        add(form.format(x=obj), 0, 'product_observation')
    for family, employees in SERVICE.items():
        for who, form in itertools.product(employees, SERVICE_OBS):
            if who == "служба доставки":  # do not manufacture ungrammatical inflections
                continue
            add(form.format(x=who), 0, family + '_outcome')
    # Minimal pairs share actor, time, event, and object vocabulary.
    # An outcome or explicit experiential evidence distinguishes the retrospective reviews.
    for event, time in itertools.product(SCHEDULE, TIME):
        if (event, time) != ("встреча", "в три часа"):
            add(f"{event} {time}", 1, 'schedule_simple')
        add(f"{event} назначена {time}", 1, 'schedule_assigned')
        add(f"{event} началась {time}, но не успели проверить документы", 0, 'event_outcome')
        add(f"{event} прошла {time}, организаторы всё объяснили", 0, 'event_outcome')
    for obj, when in itertools.product(OBJECTS, HOUR):
        add(f"забери {obj} {when}", 1, 'household_request')
        add(f"не забудь про {obj} {when}", 1, 'household_reminder')
        add(f"забрали {obj} {when}, упаковка целая", 0, 'purchase_outcome')
        add(f"{obj} доставили {when}, без повреждений", 0, 'purchase_outcome')
    for chore, time in itertools.product(CHORE, TIME):
        add(f"не забудь {chore} {time}", 1, 'household_reminder')
        add(f"нужно {chore} {time}", 1, 'household_reminder')
    for topic in TOPIC:
        for form in ('объясни {}', 'кто может рассказать про {}', 'подскажи, как лучше объяснить {}', 'будем сегодня изучать {}', 'можно рассказать про {}', 'помоги выяснить {}', 'прочитай про {}'):
            add(form.format(topic), 1, 'general_questions')
    for offset in range(5, 65):
        add(f'{offset} {offset+1} {offset+2} {offset+3}', 1, 'counting_digits')
        add(f'{offset} плюс {offset+5} равно {offset*2+5}', 1, 'arithmetic')
    numbers = ("один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять", "десять")
    for start in range(7):
        for size in (2, 3, 4):
            add(" ".join(numbers[start:start+size]), 1, 'counting_words')
    # Contextless messages stay out of automatic analysis. Do not equate this with OOD gold on its own.
    return out, tuple(AMBIGUOUS)

FIXTURES = (
    Case("Пришлось возвращать обогреватель: кнопка западает", 0, "blind_appliances", 'authored_qa'),
    Case("Две салфетки в наборе", 0, "blind_product", 'authored_qa'),
    Case("В зале было прохладно, а кресла удобные", 0, "blind_experience", 'authored_qa'),
    Case("Оплатили на стойке, чек дали", 0, "blind_checkout", 'authored_qa'),
    Case("Опять дверь в салоне заедает, ждала полчаса", 0, "blind_experience", 'authored_qa'),
    Case("Для детской самое то", 0, "blind_colloquial", 'authored_qa'),
    Case("Заряда хватило на сутки", 0, "blind_product", 'authored_qa'),
    Case("Я расстроена, срок ремонта сорвали", 0, "blind_service", 'authored_qa'),
    Case("Купон сработал, заказ получен", 0, "blind_checkout", 'authored_qa'),
    Case("Доставщик минут за сорок приехал", 0, "blind_asrstyle", 'authored_qa'),
    Case("На велике тормоза тугие", 0, "blind_colloquial", 'authored_qa'),
    Case("Встреча в три часа", 1, "blind_schedule", 'authored_qa'),
    Case("Давай пересечёмся возле метро в семь", 1, "blind_schedule", 'authored_qa'),
    Case("Собрание начнётся к половине четвёртого", 1, "blind_schedule", 'authored_qa'),
    Case("Договорились на 13:15 у фонтана", 1, "blind_schedule", 'authored_qa'),
    Case("Буду минут через пятнадцать", 1, "blind_schedule", 'authored_qa'),
    Case("Позови всех к синей двери", 1, "blind_request", 'authored_qa'),
    Case("Где зимой ночуют стрижи?", 1, "blind_questions", 'authored_qa'),
    Case("До завтра не забудьте текст для выступления", 1, "blind_request", 'authored_qa'),
    Case("1 2 3 4", 1, "blind_math", 'authored_qa'),
    Case("Семнадцать минус восемь", 1, "blind_math", 'authored_qa'),
    Case("щщвв пфпф ййюю", 1, "blind_noise", 'authored_qa'),
    Case("===> ### $$$ ???", 1, "blind_noise", 'authored_qa'),
    Case("for x in values: total += x", 1, "blind_code", 'authored_qa'),
    Case("напиши цикл с выходом по условию", 1, "blind_code", 'authored_qa'),
)
